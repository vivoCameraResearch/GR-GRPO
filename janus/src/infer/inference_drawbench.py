#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DrawBench evaluation for Janus-Pro (AR T2I)

Metrics:
- HPSv2.1
- PickScore
- ImageReward
- UnifiedReward (via sglang OpenAI-compatible endpoint)
- DeQA (via reward-server pickle HTTP)
- Aesthetic predictor (LAION linear head on CLIP ViT-L/14)

Aggregation:
- mean@K
- best@K

Default K=4 to align with AR-GRPO's drawbench reward eval default sample_num. (see AR-GRPO test_t2i_rewards.py)
"""

from __future__ import annotations

import os
import io
import re
import json
import time
import math
import base64
import pickle
import random
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn

# ----------------------------
# 0) Import your Janus generator
# ----------------------------
# Change this import to your real module path
from inference_geneval import JanusTxt2Img, GenConfig  # noqa: F401


# ----------------------------
# 1) Prompt loading (supports AR-GRPO drawbench json)
# ----------------------------
def load_drawbench_prompts(path: str) -> List[Dict[str, Any]]:
    """
    Supports:
    - AR-GRPO format: a JSON list, each item like:
      {"id": "...", "conversations":[{"from":"human","value":"..."} , ...]}
    - JSONL: each line contains {"prompt": "..."} or {"text": "..."}
    - Plain JSON list[str]
    Returns list of dict: {"id": str, "prompt": str}
    """
    if path.endswith(".jsonl"):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                p = obj.get("prompt") or obj.get("text") or obj.get("instruction")
                if p is None:
                    raise ValueError(f"Bad JSONL record at line {i}: {obj}")
                out.append({"id": obj.get("id", f"{i:05d}"), "prompt": p})
        return out

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], str):
        return [{"id": f"{i:05d}", "prompt": p} for i, p in enumerate(data)]

    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
        # AR-GRPO drawbench json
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

    raise ValueError(f"Unsupported prompt file: {path}")


# ----------------------------
# 2) Utilities
# ----------------------------
def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pil_open_rgb(path: str) -> Image.Image:
    im = Image.open(path)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def to_data_url_png(path: str) -> str:
    im = pil_open_rgb(path)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def safe_max(xs: List[float]) -> float:
    return float(np.max(xs)) if xs else float("nan")


# ----------------------------
# 3) Scorers
# ----------------------------
class PickScoreScorer:
    """
    As in HF model card: yuvalkirstain/PickScore_v1 with laion/CLIP-ViT-H-14...
    returns raw score (logit_scale * cosine).
    """
    def __init__(self, device: str = "cuda"):
        from transformers import AutoProcessor, AutoModel

        self.device = device
        self.processor = AutoProcessor.from_pretrained("laion/CLIP-ViT-H-14-laion2B-s32B-b79K")
        self.model = AutoModel.from_pretrained("yuvalkirstain/PickScore_v1").eval().to(device)

    @torch.inference_mode()
    def score_batch(self, prompts: List[str], image_paths: List[str]) -> List[float]:
        assert len(prompts) == len(image_paths)
        images = [pil_open_rgb(p) for p in image_paths]

        image_inputs = self.processor(
            images=images,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)
        text_inputs = self.processor(
            text=prompts,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self.device)

        img_emb = self.model.get_image_features(**image_inputs)
        img_emb = img_emb / torch.norm(img_emb, dim=-1, keepdim=True)

        txt_emb = self.model.get_text_features(**text_inputs)
        txt_emb = txt_emb / torch.norm(txt_emb, dim=-1, keepdim=True)

        # elementwise dot (prompt_i, image_i)
        scores = self.model.logit_scale.exp() * torch.sum(txt_emb * img_emb, dim=-1)
        return scores.detach().float().cpu().tolist()


class ImageRewardScorer:
    def __init__(self, device: str = "cuda"):
        import ImageReward as reward
        self.device = device
        self.model = reward.load("ImageReward-v1.0")

    @torch.inference_mode()
    def score_batch(self, prompts: List[str], image_paths: List[str]) -> List[float]:
        # ImageReward's score() takes (prompt, path)
        out = []
        for p, img in zip(prompts, image_paths):
            out.append(float(self.model.score(p, img)))
        return out


class AestheticScorer:
    """
    LAION aesthetic predictor linear head (vit_l_14) on CLIP ViT-L/14 image embedding (768-d).
    """
    def __init__(self, device: str = "cuda"):
        from transformers import CLIPProcessor, CLIPModel
        from urllib.request import urlretrieve
        from os.path import expanduser

        self.device = device
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").eval().to(device)

        home = expanduser("~")
        cache_folder = os.path.join(home, ".cache", "aesthetic_predictor")
        os.makedirs(cache_folder, exist_ok=True)
        self.weight_path = os.path.join(cache_folder, "sa_0_4_vit_l_14_linear.pth")
        if not os.path.exists(self.weight_path):
            url = "https://github.com/LAION-AI/aesthetic-predictor/blob/main/sa_0_4_vit_l_14_linear.pth?raw=true"
            urlretrieve(url, self.weight_path)

        self.head = nn.Linear(768, 1)
        state = torch.load(self.weight_path, map_location="cpu")
        self.head.load_state_dict(state)
        self.head.eval().to(device)

    @torch.inference_mode()
    def score_batch(self, image_paths: List[str], batch_size: int = 16) -> List[float]:
        scores: List[float] = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            images = [pil_open_rgb(p) for p in batch]
            inputs = self.clip_processor(images=images, return_tensors="pt").to(self.device)
            img_feat = self.clip_model.get_image_features(**inputs)
            img_feat = img_feat / torch.norm(img_feat, dim=-1, keepdim=True)
            s = self.head(img_feat).squeeze(-1)
            scores.extend(s.detach().float().cpu().tolist())
        return scores


class HPSv21Scorer:
    """
    Local HPSv2.1 scorer (no HF download, no HTTP).
    Returns scaled logits: exp(logit_scale) * cosine, matching common HPS benchmark scale (tens).
    """
    def __init__(
        self,
        hps_ckpt_path: str = 'checkpoints/HPSv2/HPS_v2.1_compressed.pt',
        clip_bin_path: str = 'checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin',
        device: str = "cuda",
    ):
        import os
        import torch
        from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
        from PIL import ImageOps

        self.torch = torch
        self.ImageOps = ImageOps

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        # 1) Build CLIP backbone and load local pretrained weights (no download)
        model, _, preprocess_val = create_model_and_transforms(
            "ViT-H-14",
            pretrained=clip_bin_path,   # local open_clip_pytorch_model.bin
            precision="fp32",
            device=device,
            jit=False,
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False,
        )

        # 2) Load HPS head ckpt (local pt)
        ckpt = torch.load(hps_ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)

        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        self.model = model
        self.preprocess = preprocess_val
        self.tokenizer = get_tokenizer("ViT-H-14")

    def _to_scaled_logits(self, out: dict, cos: "torch.Tensor") -> "torch.Tensor":
        """
        Convert cosine scores to scaled logits using logit_scale.
        OpenCLIP may return logit_scale either as exp(logit_scale) or raw logit_scale.
        We handle both robustly.
        """
        torch = self.torch

        scale = out.get("logit_scale", None)
        if scale is None and hasattr(self.model, "logit_scale"):
            scale = self.model.logit_scale

        if scale is None:
            return cos

        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor(float(scale), device=cos.device)

        scale = scale.flatten()[0]
        # heuristic: if scale is small (<10), treat as raw logit_scale and exp it
        if float(scale.detach().cpu()) < 10.0:
            scale = scale.exp()

        return cos * scale

    @torch.inference_mode()
    def score_group(self, image_paths_for_one_prompt: List[str], prompt: str) -> List[float]:
        torch = self.torch

        # Load & preprocess images
        images = []
        for p in image_paths_for_one_prompt:
            im = pil_open_rgb(p)
            # handle exif orientation
            im = self.ImageOps.exif_transpose(im)
            images.append(im)

        img_t = torch.stack([self.preprocess(im) for im in images], dim=0).to(self.device, non_blocking=True)

        # Repeat prompt for each image
        prompts = [prompt] * len(images)
        txt_t = self.tokenizer(prompts)
        if hasattr(txt_t, "to"):
            txt_t = txt_t.to(self.device, non_blocking=True)

        # autocast only on cuda
        if str(self.device).startswith("cuda"):
            autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            class _Null:
                def __enter__(self): return None
                def __exit__(self, *args): return False
            autocast_ctx = _Null()

        with autocast_ctx:
            out = self.model(img_t, txt_t)
            img_f = out["image_features"]
            txt_f = out["text_features"]
            # cosine (features are normalized in open_clip)
            cos = (img_f * txt_f).sum(dim=-1)
            scores = self._to_scaled_logits(out, cos)

        return scores.float().detach().cpu().tolist()


class DeQAScorerHTTP:
    """
    DeQA via reward-server (pickle HTTP), same protocol as AR-GRPO reward_utils/deqa_client.py
    Default URL matches common local deployment (adjust to your server).
    reward-server normalizes by /5 in its compute_deqascore().
    """
    def __init__(self, url: str = "http://127.0.0.1:18086", timeout: int = 120):
        import requests
        from requests.adapters import HTTPAdapter, Retry

        self.url = url
        self.timeout = timeout
        sess = requests.Session()
        retries = Retry(total=20, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504], allowed_methods=False)
        sess.mount("http://", HTTPAdapter(max_retries=retries))
        self.sess = sess

    def score_batch(self, image_paths: List[str], batch_size: int = 64) -> List[float]:
        all_scores: List[float] = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i : i + batch_size]
            jpeg_images: List[bytes] = []
            for p in batch:
                im = pil_open_rgb(p)
                buf = io.BytesIO()
                im.save(buf, format="JPEG")
                jpeg_images.append(buf.getvalue())
            payload = pickle.dumps({"images": jpeg_images})
            r = self.sess.post(self.url, data=payload, timeout=self.timeout)
            out = pickle.loads(r.content)["outputs"]
            all_scores.extend([float(x) for x in out])
        return all_scores


class UniRewardSGLang:
    """
    UnifiedReward via sglang OpenAI-compatible endpoint.
    Assumes you started server similar to AR-GRPO README:
      python -m sglang.launch_server --model-path CodeGoat24/UnifiedReward-7b-v1.5 --api-key unireward --port 17140 --chat-template chatml-llava ...
    """
    def __init__(self, base_url: str = "http://127.0.0.1:17140/v1/chat/completions", api_key: str = "unireward", timeout: int = 180):
        import requests
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.sess = requests.Session()

        self.system_prompt = (
            "You are a strict reward model for text-to-image generation. "
            "Given a prompt and an image, rate the image on three dimensions: "
            "alignment, coherence, style. Each is a continuous score from 1 to 5. "
            "Return ONLY a JSON object: {\"alignment\": <float>, \"coherence\": <float>, \"style\": <float>}."
        )

    def _extract_json(self, text: str) -> Dict[str, float]:
        # grab first {...}
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError(f"UniReward output not JSON: {text[:200]}")
        obj = json.loads(m.group(0))
        return {
            "alignment": float(obj["alignment"]),
            "coherence": float(obj["coherence"]),
            "style": float(obj["style"]),
        }

    def score_one(self, prompt: str, image_path: str) -> Dict[str, float]:
        img_url = to_data_url_png(image_path)
        payload = {
            "model": "unireward",
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"PROMPT:\n{prompt}"},
                        {"type": "image_url", "image_url": {"url": img_url}},
                    ],
                },
            ],
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        r = self.sess.post(self.base_url, json=payload, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        return self._extract_json(text)

# ----------------------------
# 4) Main evaluation loop
# ----------------------------
def main():
    ap = argparse.ArgumentParser("DrawBench eval for Janus-Pro")
    ap.add_argument("--model-path", required=True, type=str)
    ap.add_argument("--prompts", required=True, type=str, help="drawbench json/jsonl (e.g., AR-GRPO benchmark/drawbench/drawbench_test_1000.json)")
    ap.add_argument("--out-dir", required=True, type=str)
    ap.add_argument("--num-images", default=4, type=int, help="K images per prompt (default=4)")
    ap.add_argument("--seed", default=0, type=int)
    ap.add_argument("--cfg", default=5.0, type=float)
    ap.add_argument("--temperature", default=1.0, type=float)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])

    # enable/disable metrics
    ap.add_argument("--no-hps", action="store_true")
    ap.add_argument("--no-pickscore", action="store_true")
    ap.add_argument("--no-imagereward", action="store_true")
    ap.add_argument("--no-aesthetic", action="store_true")
    ap.add_argument("--no-deqa", action="store_true")
    ap.add_argument("--no-unireward", action="store_true")

    ap.add_argument("--deqa-url", default="http://127.0.0.1:18086", type=str)
    ap.add_argument("--unireward-url", default="http://127.0.0.1:17140/v1/chat/completions", type=str)
    ap.add_argument("--unireward-key", default="unireward", type=str)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    prompts = load_drawbench_prompts(args.prompts)

    # init generator (your code)
    gen_cfg = GenConfig(
        temperature=args.temperature,
        parallel_size=args.num_images,
        cfg_weight=args.cfg,
        dtype=args.dtype,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    generator = JanusTxt2Img(args.model_path, gen_cfg)

    # init scorers
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hps = None if args.no_hps else HPSv21Scorer()
    pick = None if args.no_pickscore else PickScoreScorer(device=device)
    ir = None if args.no_imagereward else ImageRewardScorer(device=device)
    aest = None if args.no_aesthetic else AestheticScorer(device=device)
    deqa = None if args.no_deqa else DeQAScorerHTTP(url=args.deqa_url)
    ur = None if args.no_unireward else UniRewardSGLang(base_url=args.unireward_url, api_key=args.unireward_key)

    results_jsonl = os.path.join(args.out_dir, "results.jsonl")
    scores_jsonl = os.path.join(args.out_dir, "scores.jsonl")

    # summary accumulators (prompt-level mean@K / best@K)
    agg = {
        "hps_mean": [], "hps_best": [],
        "pick_mean": [], "pick_best": [],
        "ir_mean": [], "ir_best": [],
        "aest_mean": [], "aest_best": [],
        "deqa_mean": [], "deqa_best": [],
        "ur_mean": [], "ur_best": [],
        # also store raw dims for UniReward
        "ur_align_mean": [], "ur_coh_mean": [], "ur_style_mean": [],
    }

    t0 = time.time()
    with open(results_jsonl, "w", encoding="utf-8") as f_res, open(scores_jsonl, "w", encoding="utf-8") as f_sc:
        for idx, item in enumerate(prompts):
            pid = item["id"]
            prompt = item["prompt"]

            sample_dir = os.path.join(args.out_dir, f"{idx:05d}_{pid}")
            os.makedirs(sample_dir, exist_ok=True)

            seed_i = args.seed + idx
            set_seed(seed_i)

            # ---- generate K images
            img_paths = generator.generate_images(
                prompt_text=prompt,
                out_dir=sample_dir,
                num_images=args.num_images,
                seed=seed_i,
                cfg_weight=args.cfg,
                temperature=args.temperature,
            )

            f_res.write(json.dumps({
                "index": idx,
                "id": pid,
                "prompt": prompt,
                "seed": seed_i,
                "image_paths": img_paths,
            }, ensure_ascii=False) + "\n")
            f_res.flush()

            # ---- score
            prompt_k = [prompt] * len(img_paths)

            rec: Dict[str, Any] = {
                "index": idx, "id": pid, "prompt": prompt,
                "image_paths": img_paths,
            }

            if hps is not None:
                hps_scores = hps.score_group(img_paths, prompt)
                rec["hpsv2.1"] = hps_scores
                agg["hps_mean"].append(safe_mean(hps_scores))
                agg["hps_best"].append(safe_max(hps_scores))

            if pick is not None:
                pick_scores = pick.score_batch(prompt_k, img_paths)
                rec["pickscore"] = pick_scores
                agg["pick_mean"].append(safe_mean(pick_scores))
                agg["pick_best"].append(safe_max(pick_scores))

            if ir is not None:
                ir_scores = ir.score_batch(prompt_k, img_paths)
                rec["imagereward"] = ir_scores
                agg["ir_mean"].append(safe_mean(ir_scores))
                agg["ir_best"].append(safe_max(ir_scores))

            if aest is not None:
                aest_scores = aest.score_batch(img_paths)
                rec["aesthetic"] = aest_scores
                agg["aest_mean"].append(safe_mean(aest_scores))
                agg["aest_best"].append(safe_max(aest_scores))

            if deqa is not None:
                deqa_scores = deqa.score_batch(img_paths)
                rec["deqa_norm"] = deqa_scores
                rec["deqa_raw_x5"] = [float(x) * 5.0 for x in deqa_scores]
                agg["deqa_mean"].append(safe_mean(deqa_scores))
                agg["deqa_best"].append(safe_max(deqa_scores))

            if ur is not None:
                # score each image (slow; consider batching later)
                ur_scores = []
                ur_align, ur_coh, ur_style = [], [], []
                for pth in img_paths:
                    d = ur.score_one(prompt, pth)
                    ur_align.append(d["alignment"])
                    ur_coh.append(d["coherence"])
                    ur_style.append(d["style"])
                    ur_scores.append((d["alignment"] + d["coherence"] + d["style"]) / 3.0)
                rec["unireward"] = ur_scores
                rec["unireward_alignment"] = ur_align
                rec["unireward_coherence"] = ur_coh
                rec["unireward_style"] = ur_style

                agg["ur_mean"].append(safe_mean(ur_scores))
                agg["ur_best"].append(safe_max(ur_scores))
                agg["ur_align_mean"].append(safe_mean(ur_align))
                agg["ur_coh_mean"].append(safe_mean(ur_coh))
                agg["ur_style_mean"].append(safe_mean(ur_style))

            f_sc.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_sc.flush()

            if (idx + 1) % 10 == 0:
                print(f"[{idx+1}/{len(prompts)}] done.")

    # ---- final summary
    summary = {
        "num_prompts": len(prompts),
        "num_images_per_prompt": args.num_images,
        "elapsed_sec": time.time() - t0,
        "metrics_mean@K": {
            "hpsv2.1": safe_mean(agg["hps_mean"]) if agg["hps_mean"] else None,
            "pickscore": safe_mean(agg["pick_mean"]) if agg["pick_mean"] else None,
            "imagereward": safe_mean(agg["ir_mean"]) if agg["ir_mean"] else None,
            "aesthetic": safe_mean(agg["aest_mean"]) if agg["aest_mean"] else None,
            "deqa_norm": safe_mean(agg["deqa_mean"]) if agg["deqa_mean"] else None,
            "unireward": safe_mean(agg["ur_mean"]) if agg["ur_mean"] else None,
            "unireward_alignment": safe_mean(agg["ur_align_mean"]) if agg["ur_align_mean"] else None,
            "unireward_coherence": safe_mean(agg["ur_coh_mean"]) if agg["ur_coh_mean"] else None,
            "unireward_style": safe_mean(agg["ur_style_mean"]) if agg["ur_style_mean"] else None,
        },
        "metrics_best@K": {
            "hpsv2.1": safe_mean(agg["hps_best"]) if agg["hps_best"] else None,
            "pickscore": safe_mean(agg["pick_best"]) if agg["pick_best"] else None,
            "imagereward": safe_mean(agg["ir_best"]) if agg["ir_best"] else None,
            "aesthetic": safe_mean(agg["aest_best"]) if agg["aest_best"] else None,
            "deqa_norm": safe_mean(agg["deqa_best"]) if agg["deqa_best"] else None,
            "unireward": safe_mean(agg["ur_best"]) if agg["ur_best"] else None,
        },
        "artifacts": {
            "results_jsonl": results_jsonl,
            "scores_jsonl": scores_jsonl,
        }
    }

    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


'''
python janus/src/infer/inference_drawbench.py \
    --model-path janus/outputs/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1600 \
    --prompts janus/data/hps_train_metadata.json \
    --out-dir janus/outputs/drawbench \
    --num-images 1 \
    --no-pickscore --no-imagereward --no-aesthetic --no-unireward
    
'''