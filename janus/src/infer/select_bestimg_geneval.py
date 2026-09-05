#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import pandas as pd
import numpy as np


# Try to parse: .../<prompt_id>/samples/<sample_id>.png
# e.g. /.../00029/samples/00002.png
RE_KEY = re.compile(r"/(\d+)/samples/(\d+)\.(png|jpg|jpeg|webp)$", re.IGNORECASE)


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
                raise RuntimeError(f"JSON decode error in {path}:{ln}: {e}")
    if not records:
        raise ValueError(f"Empty jsonl: {path}")
    return records


def parse_prompt_sample_id(filename: str) -> Tuple[Optional[str], Optional[str]]:
    # Normalize separators
    fn = filename.replace("\\", "/")
    m = RE_KEY.search(fn)
    if not m:
        return None, None
    return m.group(1), m.group(2)


def load_one_model(jsonl_path: str, model_name: str) -> pd.DataFrame:
    recs = read_jsonl(jsonl_path)

    rows = []
    for r in recs:
        fn = r.get("filename", None)
        if fn is None:
            continue

        prompt_id, sample_id = parse_prompt_sample_id(fn)

        # Fallback key (less ideal): metadata + basename
        if prompt_id is None or sample_id is None:
            meta = r.get("metadata", "")
            base = Path(fn).name
            key = f"fallback::{meta}::{base}"
        else:
            key = f"{prompt_id}::{sample_id}"

        rows.append({
            "key": key,
            "prompt_id": prompt_id,
            "sample_id": sample_id,
            "model": model_name,
            "filename": fn,
            "prompt": r.get("prompt", None),
            "tag": r.get("tag", None),
            "correct": bool(r.get("correct", False)),
            "reason": r.get("reason", ""),
            "metadata": r.get("metadata", None),
        })

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No valid rows loaded from {jsonl_path}")

    # 如果同一个 key 在同一模型里出现重复（极少数情况），保留第一条
    df = df.drop_duplicates(subset=["model", "key"], keep="first")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True, help="jsonl files; first one is model A")
    ap.add_argument("--names", nargs="*", default=None, help="optional model names aligned with --files")
    ap.add_argument("--mode", choices=["loose", "strict"], default="loose",
                    help="loose: A correct and at least one other incorrect; strict: A correct and all others incorrect")
    ap.add_argument("--out", default="ranked_geneval_A_image_level.csv")
    ap.add_argument("--topk", type=int, default=50)
    args = ap.parse_args()

    files = args.files
    if args.names:
        if len(args.names) != len(files):
            raise ValueError("--names length must match --files length")
        names = args.names
    else:
        names = ["A"] + [f"B{i}" for i in range(1, len(files))]

    # Load all models
    dfs = []
    for fp, name in zip(files, names):
        dfs.append(load_one_model(fp, name))
    all_df = pd.concat(dfs, ignore_index=True)

    # Align by key across models
    # Wide table for correctness and filenames
    correct_wide = all_df.pivot(index="key", columns="model", values="correct")
    file_wide = all_df.pivot(index="key", columns="model", values="filename")

    # Keep shared meta info (prompt/tag/prompt_id/sample_id)
    meta = all_df.sort_values(["model"]).groupby("key", as_index=False).first()
    meta = meta.set_index("key")[["prompt_id", "sample_id", "prompt", "tag", "metadata"]]

    # Merge
    df = meta.join(correct_wide, how="left").join(file_wide.add_prefix("file_"), how="left")
    df = df.reset_index()

    # Compute margins / wins
    a_name = names[0]
    other_names = names[1:]

    df["A_correct"] = df[a_name].fillna(False).astype(bool)
    # For missing opponent entries, treat as NaN -> not counted as fail by default
    fail_counts = []
    for m in other_names:
        fail_counts.append((df["A_correct"] & (df[m] == False)).astype(int))  # False includes NaN? No, NaN==False is False
    if fail_counts:
        df["n_fail_others"] = np.sum(np.vstack([x.to_numpy() for x in fail_counts]), axis=0)
    else:
        df["n_fail_others"] = 0

    # strict: all opponents incorrect (and present); if opponent missing, we treat as not strict-win
    if other_names:
        opponents_all_false = np.ones(len(df), dtype=bool)
        for m in other_names:
            opponents_all_false &= (df[m] == False)  # NaN -> False, so strict would not pass if NaN
        df["strict_win"] = df["A_correct"] & opponents_all_false
        df["loose_win"] = df["A_correct"] & (df["n_fail_others"] > 0)
    else:
        df["strict_win"] = df["A_correct"]
        df["loose_win"] = df["A_correct"]

    if args.mode == "strict":
        picked = df[df["strict_win"]].copy()
    else:
        picked = df[df["loose_win"]].copy()

    # Identify hardest opponent (optional)
    def best_other(row):
        # among opponents, find any that is True while A is True? here we care who didn't fail
        # We'll return the first opponent that is True; otherwise empty
        for m in other_names:
            if row.get(m) is True:
                return m
        return ""

    picked["best_other_model_that_passed"] = picked.apply(best_other, axis=1)

    # Sort: primary by n_fail_others desc, then tag, then prompt_id, sample_id
    picked = picked.sort_values(
        by=["n_fail_others", "tag", "prompt_id", "sample_id"],
        ascending=[False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    # Add friendly columns: A file, and opponent files/correctness
    picked["A_filename"] = picked.get(f"file_{a_name}")

    # Save
    picked.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[Saved] {args.out}")

    # Print topk summary columns
    show_cols = ["prompt_id", "sample_id", "tag", "n_fail_others", "prompt", "A_filename"]
    # add correctness per model
    for m in names:
        show_cols.append(m)
        show_cols.append(f"file_{m}")
    print(picked.head(args.topk)[show_cols].to_string(index=False))


if __name__ == "__main__":
    main()

'''
python janus/src/infer/select_bestimg_geneval.py \
  --files janus/visualize/geneval-grpo-7B-checkpoint-1600.jsonl janus/visualize/geneval-gcpo-7B-official.jsonl janus/visualize/geneval-7B.jsonl \
  --mode loose \
  --out janus/outputs/geneval_ranked_A_image_level.csv \
  --topk 50
'''