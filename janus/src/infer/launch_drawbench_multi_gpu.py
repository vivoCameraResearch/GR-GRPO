#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import time
import json
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Optional


def read_model_paths(args) -> List[str]:
    model_paths = []

    if args.model_paths:
        model_paths.extend(args.model_paths)

    if args.model_paths_file:
        with open(args.model_paths_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                model_paths.append(line)

    # 去重但保持顺序
    dedup = []
    seen = set()
    for p in model_paths:
        if p not in seen:
            dedup.append(p)
            seen.add(p)

    if not dedup:
        raise ValueError("No model paths provided. Use --model-paths or --model-paths-file.")

    return dedup


def build_cmd(args, model_path: str) -> List[str]:
    cmd = [
        args.python_bin,
        args.script,
        "--model-path", model_path,
        "--prompts", args.prompts,
        "--out-dir", args.out_dir,
        "--num-images", str(args.num_images),
        "--seed", str(args.seed),
        "--cfg", str(args.cfg),
        "--temperature", str(args.temperature),
        "--dtype", args.dtype,
    ]
    if args.resume:
        cmd.append("--resume")
    return cmd


def safe_name(model_path: str) -> str:
    p = Path(model_path)
    parent = p.parent.name if p.parent.name else "model"
    ckpt = p.name
    return f"{parent}__{ckpt}".replace("/", "_")


def launch_job(
    gpu_id: str,
    model_path: str,
    args,
    log_dir: str,
):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = build_cmd(args, model_path)

    os.makedirs(log_dir, exist_ok=True)
    tag = safe_name(model_path)
    log_path = os.path.join(log_dir, f"{tag}.log")

    f = open(log_path, "w", encoding="utf-8")
    f.write(f"GPU={gpu_id}\n")
    f.write("CMD:\n")
    f.write(" ".join(cmd) + "\n\n")
    f.flush()

    print(f"[Launch] GPU {gpu_id} <- {model_path}")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=f,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    return {
        "proc": proc,
        "gpu_id": gpu_id,
        "model_path": model_path,
        "log_path": log_path,
        "log_fp": f,
        "start_time": time.time(),
    }


def main():
    parser = argparse.ArgumentParser("Multi-GPU launcher for generate_drawbench.py")
    parser.add_argument(
        "--script",
        type=str,
        required=True,
        help="Path to generate_drawbench.py",
    )
    parser.add_argument(
        "--python-bin",
        type=str,
        default=sys.executable,
        help="Python executable to use",
    )

    parser.add_argument("--prompts", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)

    parser.add_argument(
        "--model-paths",
        nargs="*",
        default=None,
        help="Model paths passed directly",
    )
    parser.add_argument(
        "--model-paths-file",
        type=str,
        default=None,
        help="A txt file containing one model path per line",
    )

    parser.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3,4,5,6,7",
        help="Comma-separated GPU ids, e.g. 0,1,2,3,4,5,6,7",
    )

    parser.add_argument("--num-images", default=4, type=int)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--cfg", default=5.0, type=float)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--resume", action="store_true")

    parser.add_argument(
        "--poll-interval",
        type=float,
        default=10.0,
        help="Seconds between process status checks",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./multi_gpu_logs",
        help="Directory to save per-model logs",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default="./multi_gpu_summary.json",
        help="Summary json file",
    )

    args = parser.parse_args()

    model_paths = read_model_paths(args)
    gpu_list = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if not gpu_list:
        raise ValueError("No GPUs specified.")

    print("=" * 80)
    print(f"Total model paths : {len(model_paths)}")
    print(f"GPUs              : {gpu_list}")
    print(f"Script            : {args.script}")
    print(f"Prompts           : {args.prompts}")
    print(f"Out dir           : {args.out_dir}")
    print("=" * 80)

    pending = model_paths[:]
    running: Dict[str, dict] = {}
    finished = []

    def save_summary():
        data = {
            "pending": pending,
            "running": {
                gpu: {
                    "model_path": info["model_path"],
                    "log_path": info["log_path"],
                    "pid": info["proc"].pid,
                    "elapsed_sec": round(time.time() - info["start_time"], 2),
                }
                for gpu, info in running.items()
            },
            "finished": finished,
        }
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # 初始填满 GPU
    for gpu_id in gpu_list:
        if not pending:
            break
        model_path = pending.pop(0)
        running[gpu_id] = launch_job(gpu_id, model_path, args, args.log_dir)

    save_summary()

    try:
        while running:
            time.sleep(args.poll_interval)

            freed_gpus = []
            for gpu_id, info in list(running.items()):
                ret = info["proc"].poll()
                if ret is None:
                    continue

                elapsed = time.time() - info["start_time"]
                info["log_fp"].write(f"\n[Exit] returncode={ret}, elapsed={elapsed:.1f}s\n")
                info["log_fp"].flush()
                info["log_fp"].close()

                status = "success" if ret == 0 else "failed"
                print(f"[Done] GPU {gpu_id} | {status} | {info['model_path']} | elapsed={elapsed:.1f}s")

                finished.append({
                    "gpu_id": gpu_id,
                    "model_path": info["model_path"],
                    "log_path": info["log_path"],
                    "returncode": ret,
                    "elapsed_sec": round(elapsed, 2),
                    "status": status,
                })

                del running[gpu_id]
                freed_gpus.append(gpu_id)

            # 给空出来的 GPU 补新任务
            for gpu_id in freed_gpus:
                if not pending:
                    continue
                model_path = pending.pop(0)
                running[gpu_id] = launch_job(gpu_id, model_path, args, args.log_dir)

            save_summary()

    except KeyboardInterrupt:
        print("\n[Interrupted] Terminating running jobs...")
        for gpu_id, info in running.items():
            try:
                info["proc"].terminate()
            except Exception:
                pass
            try:
                info["log_fp"].close()
            except Exception:
                pass
        save_summary()
        raise

    print("\nAll jobs finished.")
    print(f"Summary saved to: {args.summary_json}")


if __name__ == "__main__":
    main()


'''
python janus/src/infer/launch_drawbench_multi_gpu.py \
  --script janus/src/infer/generate_drawbench.py \
  --model-paths-file janus/src/infer/model_paths.txt \
  --prompts janus/data/drawbench_test_200.json \
  --out-dir janus/outputs/drawbench200 \
  --gpus 0,1,2,3,4,5,6,7 \
  --num-images 4 \
  --cfg 5.0 \
  --temperature 1.0 \
  --dtype bfloat16 \
  --resume \
  --log-dir janus/outputs/drawbench200_logs \
  --summary-json janus/outputs/drawbench200_logs/summary.json

'''