#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
根据 HPSv2.1 分数将 prompt 划分为 N 个难度等级。

输入：score_drawbench.py 产出的 *_scores.jsonl（每行含 "hpsv2.1": [s1, s2, ...]）
逻辑：
- 对每个 prompt，用其 K 张图的 hps 分数聚合（mean / best / worst）作为该 prompt 的代表分。
- 代表分越高 => prompt 越"简单"；越低 => 越"难"。
- 按 quantile（等频，各档样本数均衡）或 equal-width（等宽分数区间）切成 N 档。
- difficulty 约定：0 = 最难（分数最低档），N-1 = 最简单（分数最高档）。

输出：
- out.json：原始 metadata（按 prompt 匹配）+ 字段 hps_score / difficulty
- out.summary.json：每档统计（数量、分数区间）
- 可选 out.by_level/level_{i}.json：每档的 prompt 列表
"""

import os, json, argparse
import numpy as np
from typing import Dict, Any, List


def load_scores_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line))
    return out


def aggregate(scores: List[float], how: str) -> float:
    arr = [float(s) for s in scores if s is not None]
    if not arr:
        return float("nan")
    if how == "mean":
        return float(np.mean(arr))
    if how == "best":
        return float(np.max(arr))
    if how == "worst":
        return float(np.min(arr))
    raise ValueError(f"Unknown agg: {how}")


def main():
    ap = argparse.ArgumentParser("Grade prompt difficulty by HPSv2.1 score")
    ap.add_argument("--scores-jsonl", required=True, type=str,
                    help="score_drawbench.py 输出的 *_scores.jsonl")
    ap.add_argument("--metadata", required=True, type=str,
                    help="原始 hps_train_metadata.json，用于回填字段")
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--num-levels", default=6, type=int)
    ap.add_argument("--agg", default="mean", choices=["mean", "best", "worst"],
                    help="每个 prompt 多张图的分数聚合方式")
    ap.add_argument("--method", default="quantile", choices=["quantile", "equal-width"],
                    help="划分方式：等频分位 or 等宽区间")
    ap.add_argument("--dump-levels", action="store_true",
                    help="是否额外导出每档的 prompt 列表")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    records = load_scores_jsonl(args.scores_jsonl)

    # 读取原始 metadata（list[dict]），按 prompt 文本建立索引以回填
    with open(args.metadata, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert isinstance(meta, list), "metadata 应为 list[dict]"

    # 用 prompt 文本做匹配键（scores.jsonl 也保留了 prompt）
    score_by_prompt: Dict[str, float] = {}
    for rec in records:
        hps = rec.get("hpsv2.1")
        if hps is None:
            continue
        score_by_prompt[rec["prompt"]] = aggregate(hps, args.agg)

    # 收集所有有效分数用于分箱
    items = []  # (meta_obj, score)
    missing = 0
    for obj in meta:
        p = obj.get("prompt")
        s = score_by_prompt.get(p)
        if s is None or np.isnan(s):
            missing += 1
            items.append((obj, None))
        else:
            items.append((obj, s))

    valid_scores = np.array([s for _, s in items if s is not None], dtype=np.float64)
    if valid_scores.size == 0:
        raise RuntimeError("没有任何有效 hps 分数，请检查 scores-jsonl 是否含 hpsv2.1 字段。")

    N = args.num_levels

    # 计算分箱边界
    if args.method == "quantile":
        # 等频：N+1 个分位点
        qs = np.linspace(0, 100, N + 1)
        edges = np.percentile(valid_scores, qs)
        edges[0] = -np.inf
        edges[-1] = np.inf
    else:
        lo, hi = float(valid_scores.min()), float(valid_scores.max())
        edges = np.linspace(lo, hi, N + 1)
        edges[0] = -np.inf
        edges[-1] = np.inf

    def to_level(score: float) -> int:
        # 找 score 落在哪个区间。分数越高 -> 区间索引越大 -> 越"简单"
        # np.searchsorted 返回插入位，减 1 得到档位
        idx = int(np.searchsorted(edges, score, side="right") - 1)
        idx = max(0, min(N - 1, idx))
        # difficulty: 0=最难(分最低), N-1=最简单(分最高)
        return idx

    out_list = []
    level_counts = {i: 0 for i in range(N)}
    level_scores: Dict[int, List[float]] = {i: [] for i in range(N)}
    level_buckets: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(N)}

    for obj, s in items:
        new_obj = dict(obj)
        if s is None:
            new_obj["hps_score"] = None
            new_obj["difficulty"] = None
        else:
            lvl = to_level(s)
            new_obj["hps_score"] = round(float(s), 6)
            new_obj["difficulty"] = lvl
            level_counts[lvl] += 1
            level_scores[lvl].append(float(s))
            if args.dump_levels:
                level_buckets[lvl].append(new_obj)
        out_list.append(new_obj)

    out_path = os.path.join(args.out_dir, "hps_train_metadata_graded.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_list, f, ensure_ascii=False, indent=2)

    # 汇总
    summary = {
        "num_prompts": len(meta),
        "num_scored": int(valid_scores.size),
        "num_missing": missing,
        "num_levels": N,
        "agg": args.agg,
        "method": args.method,
        "convention": "difficulty=0 为最难(分数最低)，difficulty=N-1 为最简单(分数最高)",
        "edges": [None if np.isinf(e) else round(float(e), 6) for e in edges],
        "levels": {},
    }
    for i in range(N):
        sc = level_scores[i]
        summary["levels"][str(i)] = {
            "count": level_counts[i],
            "score_min": round(float(np.min(sc)), 6) if sc else None,
            "score_max": round(float(np.max(sc)), 6) if sc else None,
            "score_mean": round(float(np.mean(sc)), 6) if sc else None,
        }

    summary_path = os.path.join(args.out_dir, "hps_train_metadata_graded.summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.dump_levels:
        by_level_dir = os.path.join(args.out_dir, "by_level")
        os.makedirs(by_level_dir, exist_ok=True)
        for i in range(N):
            with open(os.path.join(by_level_dir, f"level_{i}.json"), "w", encoding="utf-8") as f:
                json.dump(level_buckets[i], f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nGraded metadata -> {out_path}")
    print(f"Summary -> {summary_path}")


if __name__ == "__main__":
    main()
