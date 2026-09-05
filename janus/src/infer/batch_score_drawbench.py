#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch score DrawBench images across multiple GPUs.
Each checkpoint's results.jsonl is scored on one GPU, multiple checkpoints run in parallel.
"""

import os
import sys
import time
import json
import argparse
import subprocess
from pathlib import Path
from typing import List, Dict, Optional


def parse_args():
    p = argparse.ArgumentParser("Batch score DrawBench images on multiple GPUs")
    p.add_argument(
        "--drawbench-dir",
        type=str,
        required=True,
        help="Directory containing per-checkpoint subdirs with results.jsonl",
    )
    p.add_argument(
        "--score-script",
        type=str,
        default="./janus/src/infer/score_drawbench.py",
        help="Path to score_drawbench.py",
    )
    p.add_argument(
        "--python-bin",
        type=str,
        default=sys.executable,
        help="Python executable (should be in drawbench conda env)",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Where to save scores. Default: <drawbench-dir>/scores",
    )
    p.add_argument(
        "--gpus",
        type=str,
        default="0,1,2,3,4,5,6,7",
        help="Comma-separated GPU ids",
    )
    p.add_argument(
        "--num-images",
        type=int,
        default=None,
        help="Truncate to first K images per prompt (optional)",
    )
    # Scorer flags
    p.add_argument("--enable-hps", action="store_true")
    p.add_argument("--hps-ckpt", type=str,
        default="checkpoints/HPSv2/HPS_v2.1_compressed.pt")
    p.add_argument("--hps-clip-bin", type=str,
        default="checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin")

    p.add_argument("--enable-pickscore", action="store_true")
    p.add_argument("--pickscore-model", type=str,
        default="checkpoints/PickScore_v1")
    p.add_argument("--pickscore-clip", type=str,
        default="checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K")

    p.add_argument("--enable-aesthetic", action="store_true")
    p.add_argument("--aesthetic-clip", type=str,
        default="checkpoints/clip-vit-large-patch14")
    p.add_argument("--aesthetic-head", type=str,
        default="checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth")

    p.add_argument("--enable-imagereward", action="store_true")
    p.add_argument("--imagereward-ckpt", type=str,
        default="checkpoints/ImageReward")

    p.add_argument("--enable-deqa", action="store_true")
    p.add_argument("--deqa-url", type=str, default="http://127.0.0.1:18086")

    p.add_argument("--enable-unireward", action="store_true")
    p.add_argument("--unireward-url", type=str, default="http://127.0.0.1:17140/v1/chat/completions")
    p.add_argument("--unireward-key", type=str, default="unireward")
    p.add_argument("--unireward-model", type=str, default="unireward")

    p.add_argument("--resume", action="store_true", help="Skip checkpoints that already have summary JSON")
    p.add_argument("--poll-interval", type=float, default=10.0)
    p.add_argument("--log-dir", type=str, default=None, help="Default: <drawbench-dir>/score_logs")
    p.add_argument("--summary-json", type=str, default=None, help="Default: <log-dir>/score_summary.json")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def find_checkpoints(drawbench_dir: Path) -> List[str]:
    """Find all subdirs that contain results.jsonl"""
    items = []
    for child in sorted(drawbench_dir.iterdir()):
        if not child.is_dir():
            continue
        jsonl = child / "results.jsonl"
        if jsonl.exists():
            items.append(child.name)
    return items


def build_score_cmd(args, results_jsonl: str) -> List[str]:
    cmd = [
        args.python_bin,
        args.score_script,
        "--results-jsonl", results_jsonl,
        "--out-dir", args.out_dir,
    ]
    if args.num_images is not None:
        cmd += ["--num-images", str(args.num_images)]

    if args.enable_hps:
        cmd += ["--enable-hps", "--hps-ckpt", args.hps_ckpt, "--hps-clip-bin", args.hps_clip_bin]
    if args.enable_pickscore:
        cmd += ["--enable-pickscore", "--pickscore-model", args.pickscore_model, "--pickscore-clip", args.pickscore_clip]
    if args.enable_aesthetic:
        cmd += ["--enable-aesthetic", "--aesthetic-clip", args.aesthetic_clip, "--aesthetic-head", args.aesthetic_head]
    if args.enable_imagereward:
        cmd += ["--enable-imagereward", "--imagereward-ckpt", args.imagereward_ckpt]
    if args.enable_deqa:
        cmd += ["--enable-deqa", "--deqa-url", args.deqa_url]
    if args.enable_unireward:
        cmd += ["--enable-unireward", "--unireward-url", args.unireward_url,
                "--unireward-key", args.unireward_key, "--unireward-model", args.unireward_model]
    return cmd


def expected_summary_path(out_dir: str, ckpt_name: str) -> Path:
    """score_drawbench.py outputs: <out_dir>/<exp_name>_summary.json where exp_name = results_jsonl parent dir"""
    return Path(out_dir) / f"{ckpt_name}_summary.json"


def launch_one(args, gpu_id: str, ckpt_name: str, log_dir: str):
    results_jsonl = os.path.join(args.drawbench_dir, ckpt_name, "results.jsonl")
    cmd = build_score_cmd(args, results_jsonl)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{ckpt_name}.log")

    f = open(log_path, "w", encoding="utf-8")
    f.write(f"GPU={gpu_id}\nCMD: {' '.join(cmd)}\n\n")
    f.flush()

    print(f"[Launch] GPU {gpu_id} <- {ckpt_name}")
    proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, text=True, bufsize=1)

    return {"proc": proc, "gpu_id": gpu_id, "ckpt_name": ckpt_name, "log_path": log_path, "log_fp": f, "start_time": time.time()}


def main():
    args = parse_args()

    drawbench_dir = Path(args.drawbench_dir).resolve()
    if not drawbench_dir.exists():
        raise FileNotFoundError(f"drawbench-dir not found: {drawbench_dir}")

    if args.out_dir is None:
        args.out_dir = str(drawbench_dir / "scores")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.log_dir is None:
        args.log_dir = str(drawbench_dir / "score_logs")
    os.makedirs(args.log_dir, exist_ok=True)

    if args.summary_json is None:
        args.summary_json = os.path.join(args.log_dir, "score_summary.json")

    gpu_list = [x.strip() for x in args.gpus.split(",") if x.strip()]
    if not gpu_list:
        raise ValueError("No GPUs specified.")

    ckpts = find_checkpoints(drawbench_dir)
    if not ckpts:
        print(f"No checkpoints with results.jsonl found under: {drawbench_dir}")
        return

    # Filter by resume
    pending = []
    skipped = []
    for ckpt_name in ckpts:
        if args.resume:
            summary_path = expected_summary_path(args.out_dir, ckpt_name)
            if summary_path.exists():
                skipped.append(ckpt_name)
                continue
        pending.append(ckpt_name)

    print("=" * 80)
    print(f"Total checkpoints : {len(ckpts)}")
    print(f"Skipped (resume)  : {len(skipped)}")
    print(f"To score          : {len(pending)}")
    print(f"GPUs              : {gpu_list}")
    print(f"Out dir           : {args.out_dir}")
    print(f"Scorers           : ", end="")
    scorers = []
    if args.enable_hps: scorers.append("HPS")
    if args.enable_pickscore: scorers.append("PickScore")
    if args.enable_aesthetic: scorers.append("Aesthetic")
    if args.enable_imagereward: scorers.append("ImageReward")
    if args.enable_deqa: scorers.append("DeQA")
    if args.enable_unireward: scorers.append("UniReward")
    print(", ".join(scorers) if scorers else "(none)")
    print("=" * 80)

    if args.dry_run:
        for i, ckpt_name in enumerate(pending):
            gpu_id = gpu_list[i % len(gpu_list)]
            print(f"  [RUN] {ckpt_name} -> GPU {gpu_id}")
        print("\n(Dry run, no execution)")
        return

    if not pending:
        print("All checkpoints already scored. Nothing to do.")
        return

    running: Dict[str, dict] = {}
    finished = []

    def save_summary():
        data = {
            "pending": pending,
            "running": {
                gpu: {"ckpt_name": info["ckpt_name"], "log_path": info["log_path"],
                      "pid": info["proc"].pid, "elapsed_sec": round(time.time() - info["start_time"], 2)}
                for gpu, info in running.items()
            },
            "finished": finished,
        }
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # Fill GPUs
    for gpu_id in gpu_list:
        if not pending:
            break
        ckpt_name = pending.pop(0)
        running[gpu_id] = launch_one(args, gpu_id, ckpt_name, args.log_dir)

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
                info["log_fp"].close()

                status = "success" if ret == 0 else "failed"
                print(f"[Done] GPU {gpu_id} | {status} | {info['ckpt_name']} | elapsed={elapsed:.1f}s")

                finished.append({"gpu_id": gpu_id, "ckpt_name": info["ckpt_name"],
                                 "returncode": ret, "status": status, "elapsed_sec": round(elapsed, 2)})
                del running[gpu_id]
                freed_gpus.append(gpu_id)

            for gpu_id in freed_gpus:
                if not pending:
                    continue
                ckpt_name = pending.pop(0)
                running[gpu_id] = launch_one(args, gpu_id, ckpt_name, args.log_dir)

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

    print("\n========== ALL DONE ==========")
    print(f"Total: {len(ckpts)}, Skipped: {len(skipped)}, Finished: {len(finished)}")
    failed = [f for f in finished if f["status"] == "failed"]
    if failed:
        print(f"Failed: {len(failed)}")
        for f in failed:
            print(f"  - {f['ckpt_name']} (rc={f['returncode']}, log: {os.path.join(args.log_dir, f['ckpt_name']+'.log')})")
    print(f"Summary: {args.summary_json}")


if __name__ == "__main__":
    main()

'''
python ./janus/src/infer/batch_score_drawbench.py \
  --drawbench-dir ./janus/outputs/drawbench200 \
  --gpus 0,1,2,3,4,5,6,7 \
  --enable-hps \
  --enable-pickscore \
  --enable-aesthetic \
  --enable-imagereward \
  --enable-deqa \
  --resume \
  --dry-run



'''