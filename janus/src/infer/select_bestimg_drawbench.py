#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rank prompts where model A (the 1st jsonl) outperforms other models.

Assumes each jsonl line looks like:
{
  "id": "...",
  "prompt": "...",
  "image_paths": ["...0.png", "...1.png", "...2.png", "...3.png"],
  "hpsv2.1": [.., .., .., ..],
  "pickscore": [.., .., .., ..],
  ...
}
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd


META_KEYS = {"index", "id", "prompt", "image_paths", "image_path"}


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise RuntimeError(f"JSON decode error: {path}:{ln}: {e}")
    if not records:
        raise ValueError(f"Empty jsonl: {path}")
    return records


def expand_images(records: List[Dict[str, Any]], model_label: str, align_by: str) -> pd.DataFrame:
    """
    Expand each prompt record into per-image rows, so we can pick best-of-N images.
    """
    rows = []
    for r in records:
        if align_by == "id":
            key = r.get("id", None)
            if key is None:
                # fallback
                key = r.get("prompt", r.get("index"))
        else:
            key = r.get("prompt", None)
            if key is None:
                key = r.get("id", r.get("index"))

        prompt = r.get("prompt", None)

        image_paths = r.get("image_paths", r.get("image_path"))
        if image_paths is None:
            continue
        if isinstance(image_paths, str):
            image_paths = [image_paths]
        n = len(image_paths)

        for i in range(n):
            row = {
                "model": model_label,
                "prompt_key": key,
                "prompt": prompt,
                "image_idx": i,
                "image_path": image_paths[i],
            }
            for k, v in r.items():
                if k in META_KEYS:
                    continue
                # list per image
                if isinstance(v, list) and len(v) == n and (isinstance(v[i], (int, float)) or v[i] is None):
                    row[k] = v[i]
                # scalar per prompt (rare)
                elif isinstance(v, (int, float)):
                    row[k] = v
            rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No valid rows after expanding images. Check jsonl format.")
    return df


def common_metrics(df_long: pd.DataFrame, model_labels: List[str]) -> List[str]:
    metric_cols = [c for c in df_long.columns if c not in ["model", "prompt_key", "prompt", "image_idx", "image_path"]]
    avail = {}
    for lab in model_labels:
        avail[lab] = {m for m in metric_cols if df_long.loc[df_long.model == lab, m].notna().any()}
    inter = sorted(set.intersection(*avail.values())) if avail else []
    return inter


def build_combo_score(df: pd.DataFrame, metrics: List[str], combine: str) -> pd.DataFrame:
    out = df.copy()
    if len(metrics) == 1:
        out["_combo"] = out[metrics[0]].astype(float)
        return out

    if combine not in {"zmean", "sum"}:
        raise ValueError("--combine must be 'zmean' or 'sum'")

    if combine == "sum":
        out["_combo"] = out[metrics].astype(float).sum(axis=1)
        return out

    # zmean: z-score each metric across all images (all models), then mean
    zcols = []
    for m in metrics:
        x = out[m].astype(float)
        mu = x.mean(skipna=True)
        sd = x.std(skipna=True)
        if not np.isfinite(sd) or sd == 0:
            sd = 1.0
        col = f"__z_{m}"
        out[col] = (x - mu) / sd
        zcols.append(col)
    out["_combo"] = out[zcols].mean(axis=1)
    return out


def rank_A_vs_others(
    df_long: pd.DataFrame,
    model_labels: List[str],
    metrics: List[str],
    combine: str,
    only_wins: bool,
) -> pd.DataFrame:
    df = build_combo_score(df_long, metrics, combine=combine)

    # pick best image per (model, prompt_key)
    idx = df.groupby(["model", "prompt_key"])["_combo"].idxmax()
    best = df.loc[idx, ["model", "prompt_key", "prompt", "image_idx", "image_path", "_combo"]].rename(columns={"_combo": "score"})

    # wide scores
    wide = best.pivot(index="prompt_key", columns="model", values="score")
    prompt = best.groupby("prompt_key")["prompt"].first()
    best_path = best.set_index(["prompt_key", "model"])["image_path"].unstack()
    best_idx = best.set_index(["prompt_key", "model"])["image_idx"].unstack()

    res = pd.DataFrame({"prompt_key": wide.index, "prompt": prompt.reindex(wide.index).values})

    for lab in model_labels:
        res[f"{lab}_score"] = wide[lab].values
        res[f"{lab}_best_image"] = best_path[lab].values
        res[f"{lab}_best_idx"] = best_idx[lab].values

    others = [m for m in model_labels if m != "A"]
    other_scores = np.vstack([res[f"{m}_score"].to_numpy() for m in others])
    res["best_other_score"] = np.nanmax(other_scores, axis=0)
    best_other_i = np.nanargmax(other_scores, axis=0)
    res["best_other_model"] = np.array(others, dtype=object)[best_other_i]

    res["min_margin"] = res["A_score"] - res["best_other_score"]
    res["mean_margin"] = res["A_score"] - np.nanmean(other_scores, axis=0)
    res["win_rate"] = sum((res["A_score"] > res[f"{m}_score"]).astype(int) for m in others) / len(others)

    # best other image path
    def _lookup_other(row):
        m = row["best_other_model"]
        return row[f"{m}_best_image"], row[f"{m}_best_idx"]

    other_img = res.apply(_lookup_other, axis=1, result_type="expand")
    res["best_other_image"] = other_img[0]
    res["best_other_image_idx"] = other_img[1]

    if only_wins:
        res = res[res["min_margin"] > 0].copy()

    res = res.sort_values(["min_margin", "mean_margin"], ascending=False).reset_index(drop=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="jsonl files, 1st one is model A")
    ap.add_argument("--align-by", choices=["id", "prompt"], default="id", help="how to align prompts across files")
    ap.add_argument("--metric", default=None, help="single metric, e.g. hpsv2.1")
    ap.add_argument("--metrics", nargs="*", default=None, help="multiple metrics, e.g. hpsv2.1 pickscore imagereward aesthetic")
    ap.add_argument("--combine", choices=["zmean", "sum"], default="zmean", help="how to combine multiple metrics")
    ap.add_argument("--only-wins", action="store_true", help="keep only prompts where A beats all others")
    ap.add_argument("--out", default="ranked_A_vs_others.csv")
    ap.add_argument("--topk", type=int, default=20)
    args = ap.parse_args()

    files = args.files
    model_labels = ["A"] + [f"B{i}" for i in range(1, len(files))]

    dfs = []
    for fp, lab in zip(files, model_labels):
        recs = read_jsonl(fp)
        dfs.append(expand_images(recs, lab, align_by=args.align_by))
    df_long = pd.concat(dfs, ignore_index=True)

    # choose metrics
    if args.metrics:
        metrics = args.metrics
    elif args.metric:
        metrics = [args.metric]
    else:
        metrics = common_metrics(df_long, model_labels)
        if not metrics:
            raise ValueError("No common metrics found across all files. Please pass --metric or --metrics explicitly.")

    ranked = rank_A_vs_others(
        df_long=df_long,
        model_labels=model_labels,
        metrics=metrics,
        combine=args.combine,
        only_wins=args.only_wins,
    )

    ranked.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[Saved] {args.out}")
    print(ranked.head(args.topk)[["prompt_key", "min_margin", "A_score", "best_other_model", "best_other_score", "prompt", "A_best_image", "best_other_image"]])


if __name__ == "__main__":
    main()

'''
python janus/src/infer/select_bestimg_drawbench.py \
  --files janus/outputs/drawbench200/scores/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt1600_scores.jsonl janus/outputs/drawbench200/scores/Janus-Pro-7B_scores.jsonl janus/outputs/drawbench200/scores/Janus-Pro-7B-GCPO-HPS_scores.jsonl \
  --metrics hpsv2.1 pickscore imagereward aesthetic \
  --combine zmean \
  --only-wins \
  --out janus/outputs/drawbench200/ranked_combo.csv

'''