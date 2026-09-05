#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse, random
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from inference_geneval import JanusTxt2Img, GenConfig  # 你的生成器

def set_seed(seed: Optional[int]):
    if seed is None: 
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def load_prompts(path: str) -> List[Dict[str, Any]]:
    # 兼容：jsonl / json(list[str]) / AR-GRPO风格json(list[dict with conversations])
    if path.endswith(".jsonl"):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip(): 
                    continue
                obj = json.loads(line)
                p = obj.get("prompt") or obj.get("text") or obj.get("instruction")
                if not p:
                    continue
                out.append({"id": obj.get("id", f"{i:05d}"), "prompt": p})
        return out

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list) and data and isinstance(data[0], str):
        return [{"id": f"{i:05d}", "prompt": p} for i, p in enumerate(data)]

    if isinstance(data, list) and data and isinstance(data[0], dict):
        out = []
        for i, obj in enumerate(data):
            conv = obj.get("conversations", [])
            if conv and isinstance(conv, list):
                p = conv[0].get("value")
            else:
                p = obj.get("prompt") or obj.get("text")
            if not p:
                continue
            out.append({"id": obj.get("id", f"{i:05d}"), "prompt": p})
        return out

    raise ValueError(f"Unsupported prompts file: {path}")

def main():
    ap = argparse.ArgumentParser("Generate DrawBench images with Janus-Pro (no scoring)")
    ap.add_argument("--model-path", required=True, type=str)
    ap.add_argument("--prompts", required=True, type=str)
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--num-images", default=4, type=int)      # K
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--cfg", default=5.0, type=float)
    ap.add_argument("--temperature", default=1.0, type=float)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16","float16","float32"])
    ap.add_argument("--resume", action="store_true", help="skip prompts that already have enough images")

    args = ap.parse_args()

    print(f"args.model_path.split('/'): {args.model_path.split('/')}             args.model_path.split('/')[-2]:{args.model_path.split('/')[-2]}           args.model_path.split('/')[-1].split('-')[-1]:{args.model_path.split('/')[-1].split('-')[-1]}")

    exp_name = args.model_path.split('/')[-2] + args.model_path.split('/')[-1].split('-')[-1]
    args.out_dir = os.path.join(args.out_dir, exp_name)

    os.makedirs(args.out_dir, exist_ok=True)

    prompts = load_prompts(args.prompts)

    gen_cfg = GenConfig(
        temperature=args.temperature,
        parallel_size=args.num_images,
        cfg_weight=args.cfg,
        dtype=args.dtype,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    generator = JanusTxt2Img(args.model_path, gen_cfg)

    results_path = os.path.join(args.out_dir, "results.jsonl")
    f_out = open(results_path, "a", encoding="utf-8")

    for idx, item in enumerate(prompts):
        pid = item["id"]
        prompt = item["prompt"]
        sample_dir = os.path.join(args.out_dir, f"{idx:05d}_{pid}")
        samples_dir = os.path.join(sample_dir, "samples")

        if args.resume and os.path.isdir(samples_dir):
            existing = [fn for fn in os.listdir(samples_dir) if fn.endswith(".png")]
            if len(existing) >= args.num_images:
                continue

        os.makedirs(sample_dir, exist_ok=True)
        seed_i = args.seed + idx
        set_seed(seed_i)

        img_paths = generator.generate_images(
            prompt_text=prompt,
            out_dir=sample_dir,
            num_images=args.num_images,
            seed=seed_i,
            cfg_weight=args.cfg,
            temperature=args.temperature,
        )

        rec = {
            "index": idx,
            "id": pid,
            "prompt": prompt,
            "seed": seed_i,
            "image_paths": img_paths,
        }
        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f_out.flush()

        if (idx + 1) % 10 == 0:
            print(f"[{idx+1}/{len(prompts)}] generated.")

    f_out.close()
    print(f"Done. results.jsonl -> {results_path}")

if __name__ == "__main__":
    main()


"""
python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1600 \
    --prompts janus/data/drawbench_test_1000.json \
    --out-dir janus/outputs/drawbench_eval \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1500 \
    --prompts janus/data/drawbench_test_1000.json \
    --out-dir janus/outputs/drawbench_eval \
        --num-images 4


================================
grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt
python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1600 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1500 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1400 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-500 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-800 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4


================================
grpo-hps-7B-Soft-0alpha0-G16-eval-gcpoinit_ckpt
python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval-gcpoinit_ckpt/checkpoint-50 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval-gcpoinit_ckpt/checkpoint-1600 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4



================================
grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt
python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1600 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt/checkpoint-500 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt/checkpoint-800 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4        

python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1000 \
    --prompts janus/data/drawbench_test_200.json \
    --out-dir janus/outputs/drawbench200 \
        --num-images 4



====================grading 数据集分级
grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt
python janus/src/infer/generate_drawbench.py \
    --model-path janus/outputs/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1600 \
    --prompts janus/data/hps/hps_train_metadata.json \
    --out-dir janus/outputs/drawbench_trainset \
        --num-images 4
"""