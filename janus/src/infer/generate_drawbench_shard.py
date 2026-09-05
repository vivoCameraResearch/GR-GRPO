#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多卡分片版 DrawBench 图像生成脚本（no scoring）。

设计要点：
- 通过 --num-shards / --shard-id 把 prompt 列表按 全局 index 取模分片：
    本进程只处理满足 (idx % num_shards == shard_id) 的 prompt。
- 每张 GPU 跑一个进程（外部用 CUDA_VISIBLE_DEVICES 指定单卡），device 固定为 cuda。
- 每个分片写独立的 results.shard{shard_id}.jsonl，避免多进程写冲突。
- 图片目录使用全局 index 命名（{idx:05d}_{pid}），所有分片互不冲突，
  且记录里保留全局 index/id，后续合并按 index 排序即可保证 prompt 顺序不乱。
"""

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
    # 兼容：jsonl / json(list[str]) / json(list[dict])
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
    ap = argparse.ArgumentParser("Generate DrawBench images with Janus-Pro (sharded, no scoring)")
    ap.add_argument("--model-path", required=True, type=str)
    ap.add_argument("--prompts", required=True, type=str)
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--num-images", default=4, type=int)      # K
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--cfg", default=5.0, type=float)
    ap.add_argument("--temperature", default=1.0, type=float)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--resume", action="store_true", help="skip prompts that already have enough images")

    # 分片参数
    ap.add_argument("--num-shards", default=1, type=int, help="总分片数（一般等于 GPU 卡数）")
    ap.add_argument("--shard-id", default=0, type=int, help="本进程分片编号，范围 [0, num_shards)")

    args = ap.parse_args()

    assert 0 <= args.shard_id < args.num_shards, \
        f"shard_id={args.shard_id} 必须在 [0, {args.num_shards}) 范围内"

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

    # 每个分片写独立结果文件，避免多进程写冲突
    results_path = os.path.join(args.out_dir, f"results.shard{args.shard_id}.jsonl")
    f_out = open(results_path, "a", encoding="utf-8")

    # 仅处理属于本分片的 prompt（按全局 idx 取模）
    my_indices = [idx for idx in range(len(prompts)) if idx % args.num_shards == args.shard_id]
    print(f"[shard {args.shard_id}/{args.num_shards}] total={len(prompts)} mine={len(my_indices)}")

    done = 0
    for idx in my_indices:
        item = prompts[idx]
        pid = item["id"]
        prompt = item["prompt"]
        sample_dir = os.path.join(args.out_dir, f"{idx:05d}_{pid}")
        samples_dir = os.path.join(sample_dir, "samples")

        if args.resume and os.path.isdir(samples_dir):
            existing = [fn for fn in os.listdir(samples_dir) if fn.endswith(".png")]
            if len(existing) >= args.num_images:
                done += 1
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

        done += 1
        if done % 10 == 0:
            print(f"[shard {args.shard_id}] {done}/{len(my_indices)} generated.")

    f_out.close()
    print(f"[shard {args.shard_id}] Done. -> {results_path}")


if __name__ == "__main__":
    main()
