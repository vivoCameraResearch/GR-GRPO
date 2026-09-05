#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build KNN neighbor table for image tokens (codebook) for Janus-like multimodal models.

Outputs a torch .pt file with:
  - nbr_idx: LongTensor [V, K]
  - nbr_w:   FloatTensor [V, K]   (softmax(sim/tau) over K neighbors)
  - meta:    dict with model_id, source, V, D, K, tau, chunk, device, dtype

Typical usage:
  python build_knn_table.py \
    --model_id /path/to/janus-model \
    --out /path/to/nbr_table.pt \
    --k 64 --tau 0.07 --chunk 1024 \
    --device cuda:0 --compute_dtype float16

Notes:
- This script should be run on a single process (no DeepSpeed ZeRO-3).
- If you only have ZeRO-3 partitioned checkpoints, consolidate to full weights first.
"""

import os
import time
import argparse
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from janus.models import MultiModalityCausalLM, VLChatProcessor


# --------- helpers ---------
def get_attr_by_dotted(obj, dotted: str):
    cur = obj
    for name in dotted.split("."):
        if not hasattr(cur, name):
            return None
        cur = getattr(cur, name)
    return cur


def find_codebook_weight(model) -> Tuple[torch.Tensor, str]:
    """
    Try common paths to locate image-token embedding/codebook.
    Fall back to gen_head.weight.
    Returns: (tensor, source_string)
    """
    candidates = [
        "gen_vision_model.quantize.embedding.weight",
        "gen_vision_model.quantize.embed.weight",
        "gen_vision_model.quantizer.codebook.weight",
        "gen_vision_model.codebook.weight",
    ]
    for path in candidates:
        t = get_attr_by_dotted(model, path)
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            return t, path

    # fallback
    t = get_attr_by_dotted(model, "gen_head.weight")
    if isinstance(t, torch.Tensor) and t.numel() > 0:
        return t, "gen_head.weight(fallback)"

    raise RuntimeError(
        "Cannot locate codebook/embedding weight. Tried common Janus paths and gen_head.weight."
    )


@torch.no_grad()
def build_knn_table(
    E: torch.Tensor,  # [V, D]
    k: int,
    tau: float,
    chunk: int,
    device: torch.device,
    compute_dtype: torch.dtype,
    out_dtype_w: torch.dtype = torch.float16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build KNN neighbors using cosine similarity (E normalized).
    Returns:
      nbr_idx: [V, K] long (CPU)
      nbr_w:   [V, K] out_dtype_w (CPU)
    """
    assert E.dim() == 2, f"E must be [V,D], got {tuple(E.shape)}"
    V, D = E.shape
    if k >= V:
        raise ValueError(f"k must be < V. Got k={k}, V={V}")

    # Move to compute device
    E = E.to(device=device, dtype=torch.float32)
    E = F.normalize(E, dim=-1)
    if compute_dtype != torch.float32:
        E = E.to(dtype=compute_dtype)

    # Pre-allocate on CPU to keep GPU memory low
    nbr_idx = torch.empty((V, k), dtype=torch.long, device="cpu")
    nbr_w = torch.empty((V, k), dtype=out_dtype_w, device="cpu")

    # Use E_T cached for matmul
    E_T = E.transpose(0, 1).contiguous()  # [D, V]

    # Build chunk-wise
    for s in range(0, V, chunk):
        e = min(V, s + chunk)
        Q = E[s:e]  # [c, D]
        # sim: [c, V]
        sim = Q @ E_T

        # remove self-similarity for rows overlapping diagonal
        c = e - s
        row = torch.arange(c, device=device)
        col = s + row
        sim[row, col] = float("-inf")

        topv, topi = torch.topk(sim, k=k, dim=-1)  # [c,k]

        # weights: softmax(topv/tau) across k
        tau_eff = max(float(tau), 1e-6)
        w = torch.softmax(topv / tau_eff, dim=-1)  # [c,k]

        # move this block to CPU
        nbr_idx[s:e].copy_(topi.to("cpu", dtype=torch.long))
        nbr_w[s:e].copy_(w.to("cpu", dtype=out_dtype_w))

        # free
        del sim, topv, topi, w, Q

        if (s // chunk) % 10 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] built rows {s}..{e} / {V}")

    return nbr_idx, nbr_w


def parse_dtype(s: str) -> torch.dtype:
    s = s.lower().strip()
    if s in ["float32", "fp32"]:
        return torch.float32
    if s in ["float16", "fp16"]:
        return torch.float16
    if s in ["bfloat16", "bf16"]:
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, required=True, help="HF repo id or local path")
    ap.add_argument("--out", type=str, required=True, help="output .pt path")
    ap.add_argument("--device", type=str, default="cuda:0", help="cuda:0 / cpu")
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--chunk", type=int, default=1024, help="rows per block when computing sim")
    ap.add_argument("--load_dtype", type=str, default="bfloat16", help="dtype for model loading: bf16/fp16/fp32")
    ap.add_argument("--compute_dtype", type=str, default="float16", help="dtype for similarity matmul: fp16/bf16/fp32")
    ap.add_argument("--save_w_dtype", type=str, default="float16", help="dtype for nbr_w on disk: fp16/fp32")
    ap.add_argument("--trust_remote_code", action="store_true", help="set for Janus-like models")
    args = ap.parse_args()

    device = torch.device(args.device)
    load_dtype = parse_dtype(args.load_dtype)
    compute_dtype = parse_dtype(args.compute_dtype)
    save_w_dtype = parse_dtype(args.save_w_dtype)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f"Loading model from {args.model_id} (dtype={load_dtype}, trust_remote_code={args.trust_remote_code}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=load_dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )


    # model = AutoModelForCausalLM.from_pretrained(
    #     args.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
    # )

    model.eval()

    # Keep model on CPU; only move the codebook tensor to compute device
    # (Avoid huge GPU memory usage).
    codebook, source = find_codebook_weight(model)
    print(f"Found codebook source: {source}, shape={tuple(codebook.shape)}, dtype={codebook.dtype}")

    # IMPORTANT: detach & clone to avoid any lazy references
    E = codebook.detach().float().cpu().clone()  # [V,D] on CPU fp32
    V, D = E.shape
    print(f"Building KNN: V={V}, D={D}, K={args.k}, tau={args.tau}, chunk={args.chunk}, device={device}, compute_dtype={compute_dtype}")

    t0 = time.time()
    nbr_idx, nbr_w = build_knn_table(
        E=E,
        k=args.k,
        tau=args.tau,
        chunk=args.chunk,
        device=device,
        compute_dtype=compute_dtype,
        out_dtype_w=save_w_dtype if save_w_dtype != torch.bfloat16 else torch.float16,  # avoid bf16 on some loaders
    )
    dt = time.time() - t0

    payload = {
        "nbr_idx": nbr_idx,  # CPU
        "nbr_w": nbr_w,      # CPU
        "meta": {
            "model_id": args.model_id,
            "source": source,
            "V": int(V),
            "D": int(D),
            "K": int(args.k),
            "tau": float(args.tau),
            "chunk": int(args.chunk),
            "device": str(device),
            "load_dtype": str(load_dtype),
            "compute_dtype": str(compute_dtype),
            "save_w_dtype": str(nbr_w.dtype),
            "elapsed_sec": float(dt),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    }

    torch.save(payload, args.out)
    print(f"Saved: {args.out}")
    print(f"Done. elapsed={dt:.2f}s")


if __name__ == "__main__":
    main()



'''
python janus/src/open_r1/build_knn_table.py \
  --model_id checkpoints/Janus-Pro-1B \
  --out checkpoints/nbr_table_k64.pt \
  --k 64 --tau 0.07 --chunk 1024 \
  --device cuda:0 \
  --load_dtype bfloat16 \
  --compute_dtype float16 \
  --trust_remote_code

python janus/src/open_r1/build_knn_table.py \
  --model_id checkpoints/Janus-Pro-1B \
  --out checkpoints/nbr_table_k128.pt \
  --k 128 --tau 0.07 --chunk 16384 \
  --device cuda:0 \
  --load_dtype bfloat16 \
  --compute_dtype float16 \
  --trust_remote_code

python janus/src/open_r1/build_knn_table.py \
  --model_id checkpoints/Janus-Pro-1B \
  --out checkpoints/nbr_table_k32.pt \
  --k 32 --tau 0.07 --chunk 1024 \
  --device cuda:0 \
  --load_dtype bfloat16 \
  --compute_dtype float16 \
  --trust_remote_code


python janus/src/open_r1/build_knn_table.py \
  --model_id checkpoints/Janus-Pro-7B \
  --out checkpoints/7B_nbr_table_k64.pt \
  --k 64 --tau 0.07 --chunk 1024 \
  --device cuda:0 \
  --load_dtype bfloat16 \
  --compute_dtype float16 \
  --trust_remote_code


'''