#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合并多卡分片生成的 results.shard*.jsonl 为单一 results.jsonl。

- 读取 exp_dir 下所有 results.shard*.jsonl
- 按全局 index 排序（保证 prompt 顺序与原 metadata 一致）
- 去重（同一 index 只保留最后一条，兼容 --resume 续跑追加）
- 输出 exp_dir/results.jsonl
- 校验是否有缺失 index（可选传入 --expect-total）
"""

import os, json, glob, argparse
from typing import Dict, Any


def main():
    ap = argparse.ArgumentParser("Merge sharded results.jsonl")
    ap.add_argument("--exp-dir", required=True, type=str,
                    help="生成输出的 exp 目录，里面含 results.shard*.jsonl")
    ap.add_argument("--out-name", default="results.jsonl", type=str)
    ap.add_argument("--expect-total", default=None, type=int,
                    help="可选：期望的 prompt 总数，用于检查缺失")
    args = ap.parse_args()

    shard_files = sorted(glob.glob(os.path.join(args.exp_dir, "results.shard*.jsonl")))
    if not shard_files:
        raise FileNotFoundError(f"No results.shard*.jsonl found in {args.exp_dir}")

    print(f"Found {len(shard_files)} shard files:")
    for fp in shard_files:
        print(f"  {fp}")

    # index -> record（后写覆盖先写，兼容续跑）
    by_index: Dict[int, Any] = {}
    total_lines = 0
    for fp in shard_files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                by_index[int(rec["index"])] = rec
                total_lines += 1

    sorted_indices = sorted(by_index.keys())
    out_path = os.path.join(args.exp_dir, args.out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        for idx in sorted_indices:
            f.write(json.dumps(by_index[idx], ensure_ascii=False) + "\n")

    print(f"Merged {total_lines} lines -> {len(sorted_indices)} unique prompts.")
    print(f"Output: {out_path}")

    if args.expect_total is not None:
        present = set(sorted_indices)
        missing = [i for i in range(args.expect_total) if i not in present]
        if missing:
            print(f"WARNING: missing {len(missing)} indices. First 20: {missing[:20]}")
        else:
            print(f"OK: all {args.expect_total} indices present.")


if __name__ == "__main__":
    main()


'''
python janus/src/infer/merge_shards.py \
    --exp-dir janus/outputs/drawbench_trainset/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt1600 \
    --out-name all_results.jsonl


'''