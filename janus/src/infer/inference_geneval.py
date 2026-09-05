#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GenEval service & batch generator for Janus-Pro-1B (text→image, autoregressive)

Features
- Loads Janus-Pro-1B once, keeps it on GPU.
- REST API via FastAPI:
    • GET  /health                              -> model/device info
    • POST /generate {prompt,...}               -> generate N images for one prompt
    • POST /batch {metadata_jsonl, output_dir}  -> run GenEval set from JSONL
- Batch CLI:
    python geneval_service.py batch \
      --model-path /path/to/Janus-Pro-1B \
      --metadata-jsonl /path/to/evaluation_metadata.jsonl \
      --output-dir /path/to/out \
      --num-images 1

Notes
- Mirrors the user-provided sampling loop (CFG via cond/uncond duplication).
- Fixes the "outputs referenced before assignment" issue by tracking past_kv.
- Deterministic seeding per image when a base --seed is provided.
- Saves JPEGs and a results.jsonl mapping prompts → filepaths, seeds, indices.
"""

from __future__ import annotations
import os
import io
import json
import time
import base64
import random
import argparse
from tqdm import tqdm
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

import numpy as np
import PIL.Image
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM

# Janus
from janus.models import MultiModalityCausalLM, VLChatProcessor


# =============================
# Utility & configuration
# =============================
@dataclass
class GenConfig:
    temperature: float = 1.0
    parallel_size: int = 1              # images per prompt
    cfg_weight: float = 5.0
    image_token_num_per_image: int = 576
    img_size: int = 384
    patch_size: int = 16
    dtype: str = "bfloat16"            # "bfloat16" | "float16"
    device: str = "cuda"
    seed: Optional[int] = None
    jpeg_quality: int = 95

    def torch_dtype(self):
        if self.dtype == "bfloat16":
            return torch.bfloat16
        if self.dtype == "float16":
            return torch.float16
        return torch.float32


def set_seed(seed: Optional[int]):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================
# Model wrapper
# =============================
class JanusTxt2Img:
    def __init__(self, model_path: str, gen_cfg: GenConfig):
        self.model_path = model_path
        self.gen_cfg = gen_cfg

        # Processor / tokenizer
        self.vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(model_path)
        self.tokenizer = self.vl_chat_processor.tokenizer

        # Model
        self.mmgpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.mmgpt = self.mmgpt.to(self.gen_cfg.torch_dtype()).to(self.gen_cfg.device)
        self.mmgpt.eval()

    def _build_prompt(self, user_text: str, system_prompt: str = "") -> str:
        conversation = [
            {"role": "<|User|>", "content": user_text},
            {"role": "<|Assistant|>", "content": ""},
        ]
        sft_format = self.vl_chat_processor.apply_sft_template_for_multi_turn_prompts(
            conversations=conversation,
            sft_format=self.vl_chat_processor.sft_format,
            system_prompt=system_prompt,
        )
        # model expects an image start tag to kick off generation tokens
        prompt = sft_format + self.vl_chat_processor.image_start_tag
        return prompt

    @torch.inference_mode()
    def generate_images(
        self,
        prompt_text: str,
        out_dir: Optional[str] = None,
        num_images: Optional[int] = None,
        seed: Optional[int] = None,
        cfg_weight: Optional[float] = None,
        temperature: Optional[float] = None,
    ) -> List[str]:
        """Generate one or more images for a prompt. Returns list of filepaths (if out_dir) or base64 data URLs."""
        cfg = self.gen_cfg
        if num_images is None:
            num_images = cfg.parallel_size
        if cfg_weight is None:
            cfg_weight = cfg.cfg_weight
        if temperature is None:
            temperature = cfg.temperature

        # Build the text prompt (with SFT template + image tag)
        prompt = self._build_prompt(prompt_text)

        # Encode prompt to input IDs
        input_ids = self.vl_chat_processor.tokenizer.encode(prompt)
        input_ids = torch.LongTensor(input_ids)

        # Duplicate tokens for CFG: [cond, uncond, cond, uncond, ...]
        tokens = torch.zeros((num_images * 2, len(input_ids)), dtype=torch.long, device=cfg.device)
        for i in range(num_images * 2):
            tokens[i, :] = input_ids
            if i % 2 != 0:  # uncond rows
                # Fill interior with PAD to simulate uncond
                tokens[i, 1:-1] = self.vl_chat_processor.pad_id

        # Embeddings
        inputs_embeds = self.mmgpt.language_model.get_input_embeddings()(tokens)

        # Prepare storage for generated codebook tokens (image tokens)
        img_tok_per_img = cfg.image_token_num_per_image
        generated_tokens = torch.zeros((num_images, img_tok_per_img), dtype=torch.long, device=cfg.device)

        # Seeding (optional, per call)
        set_seed(seed)

        past_kv = None
        # Autoregressive sampling over image tokens
        for step in range(img_tok_per_img):
            outputs = self.mmgpt.language_model.model(
                inputs_embeds=inputs_embeds,
                use_cache=True,
                past_key_values=past_kv,
            )
            past_kv = outputs.past_key_values
            hidden_states = outputs.last_hidden_state  # [B, T, H]

            logits_full = self.mmgpt.gen_head(hidden_states[:, -1, :])  # [B, V]
            logit_cond = logits_full[0::2, :]
            logit_uncond = logits_full[1::2, :]

            logits = logit_uncond + cfg_weight * (logit_cond - logit_uncond)
            probs = torch.softmax(logits / max(1e-6, temperature), dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)  # [num_images, 1]
            generated_tokens[:, step] = next_token.squeeze(1)

            # Interleave for next step (cond/uncond rows share the same sampled token)
            next_token_dual = torch.cat([next_token, next_token], dim=1).reshape(-1)
            img_embeds = self.mmgpt.prepare_gen_img_embeds(next_token_dual)
            inputs_embeds = img_embeds.unsqueeze(1)  # only feed last step; rely on KV cache

        # Decode codebook tokens to images
        H = cfg.img_size // cfg.patch_size
        dec = self.mmgpt.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[num_images, 8, H, H],
        )
        dec = dec.to(torch.float32).detach().cpu().numpy().transpose(0, 2, 3, 1)  # B,H,W,C in [-1,1]
        dec = np.clip((dec + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)

        filepaths: List[str] = []
        if out_dir is not None:
            os.makedirs(out_dir+'/samples', exist_ok=True)
            for i in range(num_images):
                save_path = os.path.join(out_dir+'/samples', f"{i:05d}.png")
                PIL.Image.fromarray(dec[i]).save(save_path)
                filepaths.append(save_path)
            return filepaths
        else:
            # return base64 data URIs (useful for quick API demos)
            data_urls = []
            for i in range(num_images):
                buf = io.BytesIO()
                PIL.Image.fromarray(dec[i]).save(buf, format="JPEG", quality=cfg.jpeg_quality)
                data = base64.b64encode(buf.getvalue()).decode("utf-8")
                data_urls.append(f"data:image/jpeg;base64,{data}")
            return data_urls


# =============================
# FastAPI models
# =============================
class GenerateBody(BaseModel):
    prompt: str
    out_dir: Optional[str] = None
    num_images: Optional[int] = None
    seed: Optional[int] = None
    cfg_weight: Optional[float] = None
    temperature: Optional[float] = None

class BatchBody(BaseModel):
    metadata_jsonl: str
    output_dir: str
    num_images: int = 1
    seed: Optional[int] = None


# =============================
# Factory (so that both CLI and API can share one model)
# =============================
_app: Optional[FastAPI] = None
_backend: Optional[JanusTxt2Img] = None


def build_app(model_path: str, gen_cfg: GenConfig) -> FastAPI:
    global _app, _backend
    _backend = JanusTxt2Img(model_path, gen_cfg)

    app = FastAPI(title="Janus-Pro-1B GenEval Service", version="1.0.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "device": gen_cfg.device,
            "dtype": gen_cfg.dtype,
            "img_size": gen_cfg.img_size,
            "patch_size": gen_cfg.patch_size,
            "model_path": model_path,
        }

    @app.post("/generate")
    def generate_api(body: GenerateBody):
        assert _backend is not None
        paths_or_data = _backend.generate_images(
            prompt_text=body.prompt,
            out_dir=body.out_dir,
            num_images=body.num_images,
            seed=body.seed,
            cfg_weight=body.cfg_weight,
            temperature=body.temperature,
        )
        return {"images": paths_or_data}

    @app.post("/batch")
    def batch_api(body: BatchBody):
        assert _backend is not None
        meta_path = body.metadata_jsonl
        out_root = body.output_dir
        os.makedirs(out_root, exist_ok=True)

        # results JSONL (prompt → list of image paths)
        results_path = os.path.join(out_root, "results.jsonl")
        n_lines = 0

        with open(meta_path, "r", encoding="utf-8") as f_in, open(results_path, "w", encoding="utf-8") as f_out:
            for idx, line in enumerate(f_in):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                prompt = rec.get("prompt") or rec.get("text") or rec.get("instruction")
                if not prompt:
                    continue

                # Per-sample output dir and deterministic seed if provided
                sample_dir = os.path.join(out_root, f"{idx:05d}")
                seed_i = None if body.seed is None else (body.seed + idx)

                paths = _backend.generate_images(
                    prompt_text=prompt,
                    out_dir=sample_dir,
                    num_images=body.num_images,
                    seed=seed_i,
                )

                out_rec = {
                    "index": idx,
                    "prompt": prompt,
                    "image_paths": paths,
                    "seed": seed_i,
                    # Optional: keep original fields if useful for later scoring
                    "meta": {k: v for k, v in rec.items() if k != "prompt"},
                }
                f_out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")
                n_lines += 1

        return {"count": n_lines, "results_jsonl": results_path}

    _app = app
    return app


# =============================
# Command-line interface
# =============================

def run_batch(args: argparse.Namespace):
    cfg = GenConfig(
        temperature=args.temperature,
        parallel_size=args.num_images,
        cfg_weight=args.cfg,
        image_token_num_per_image=args.image_tokens,
        img_size=args.img_size,
        patch_size=args.patch,
        dtype=args.dtype,
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=args.seed,
    )
    backend = JanusTxt2Img(args.model_path, cfg)

    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "results.jsonl")

    with open(args.metadata_jsonl, "r", encoding="utf-8") as f_in:
        total = sum(1 for _ in f_in)

    with open(args.metadata_jsonl, "r", encoding="utf-8") as f_in, open(results_path, "w", encoding="utf-8") as f_out:
        for idx, line in enumerate(tqdm(f_in, total=total, desc="Reading", unit="lines")):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prompt = rec.get("prompt")
            if not prompt:
                continue

            sample_dir = os.path.join(args.output_dir, f"{idx:05d}")
            os.makedirs(sample_dir, exist_ok=True)
            with open(os.path.join(sample_dir, "metadata.jsonl"), "w") as f:
                f.write(json.dumps(rec))
            seed_i = None if args.seed is None else (args.seed + idx)

            paths = backend.generate_images(
                prompt_text=prompt,
                out_dir=sample_dir,
                num_images=args.num_images,
                seed=seed_i,
            )

            out_rec = {
                "index": idx,
                "prompt": prompt,
                "image_paths": paths,
                "seed": seed_i,
                "meta": {k: v for k, v in rec.items() if k != "prompt"},
            }
            f_out.write(json.dumps(out_rec, ensure_ascii=False) + "\n")

    print(f"Done. Wrote {results_path}")


def main():
    parser = argparse.ArgumentParser(description="Janus-Pro-1B GenEval service & batch generator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # serve
    p_srv = sub.add_parser("serve", help="Launch FastAPI server with Uvicorn")
    p_srv.add_argument("--model-path", required=True, type=str)
    p_srv.add_argument("--host", default="0.0.0.0", type=str)
    p_srv.add_argument("--port", default=8000, type=int)
    p_srv.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p_srv.add_argument("--temperature", default=1.0, type=float)
    p_srv.add_argument("--cfg", default=5.0, type=float)
    p_srv.add_argument("--num-images", default=1, type=int)
    p_srv.add_argument("--image-tokens", default=576, type=int)
    p_srv.add_argument("--img-size", default=384, type=int)
    p_srv.add_argument("--patch", default=16, type=int)

    # batch
    p_b = sub.add_parser("batch", help="Run GenEval metadata JSONL and save images + results.jsonl")
    p_b.add_argument("--model-path", required=True, type=str)
    p_b.add_argument("--metadata-jsonl", required=True, type=str)
    p_b.add_argument("--output-dir", required=True, type=str)
    p_b.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p_b.add_argument("--temperature", default=1.0, type=float)
    p_b.add_argument("--cfg", default=5.0, type=float)
    p_b.add_argument("--num-images", default=1, type=int)
    p_b.add_argument("--image-tokens", default=576, type=int)
    p_b.add_argument("--img-size", default=384, type=int)
    p_b.add_argument("--patch", default=16, type=int)
    p_b.add_argument("--seed", default=None, type=int)

    args = parser.parse_args()

    if args.cmd == "serve":
        cfg = GenConfig(
            temperature=args.temperature,
            parallel_size=args.num_images,
            cfg_weight=args.cfg,
            image_token_num_per_image=args.image_tokens,
            img_size=args.img_size,
            patch_size=args.patch,
            dtype=args.dtype,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        app = build_app(args.model_path, cfg)
        # Run uvicorn programmatically to avoid separate command
        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port)

    elif args.cmd == "batch":
        run_batch(args)


if __name__ == "__main__":
    main()

'''
export PYTHONPATH=$PYTHONPATH:janus/src

384*384
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path checkpoints/GCPO/Janus-Pro-1B-GCPO-Geneval \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-gcpo-1B-official \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

  
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path checkpoints/GCPO/Janus-Pro-7B-GCPO-Geneval \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-gcpo-7B-official \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0
  

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/gcpo_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-gcpo-1B \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

  
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/gcpo-7B_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-gcpo-7B-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0  

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/gcpo-7B-a100_ckpt/checkpoint-1400 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-gcpo-7B-a100-checkpoint-1400 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0   

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/gcpo-7B-a100_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-gcpo-7B-a100-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-7B_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-7B-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-7B_first30_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-7B_first30-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-distill_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-distill-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-distill-chosereject_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-distill-chosereject-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-distill-topgroup_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-distill-topgroup-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/1B-distill_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-1B-distill-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/1B-distill-reverse_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-1B-distill-reverse-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-noStd_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-1B-noStd-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-7B-noStd_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-7B-noStd-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-tokenlevel-onpilicydistill-distilledinit_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-tokenlevel-onpilicydistill-distilledinit-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-tokenlevel-onpilicydistill-envreward-distilledinit_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-tokenlevel-onpilicydistill-envreward-distilledinit-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64_ckpt/checkpoint-400 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-checkpoint-400 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G8-eval_ckpt/checkpoint-750 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G8-eval-checkpoint-750 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G8-eval_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G8-eval-checkpoint-1600 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval_ckpt/checkpoint-300 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-checkpoint-300 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval_ckpt/checkpoint-350 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-checkpoint-350 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-kl0_ckpt/checkpoint-300 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-kl0-checkpoint-300 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-kl0_ckpt/checkpoint-350 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-kl0-checkpoint-350 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

生成16张
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G8-eval_ckpt/checkpoint-1600 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G8-eval-checkpoint-1600-num16 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 16 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

生成16张 训练集 
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G8-eval_ckpt/checkpoint-1600 \
  --metadata-jsonl janus/data/geneval_train_metadata.jsonl \
  --output-dir janus/visualize/trainset-geneval-grpo-1B-Init-G8-eval-checkpoint-1600-num16 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 16 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0


python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-ksample404-speed_ckpt/checkpoint-300 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-ksample404-speed-checkpoint-300 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-ksample404-speed_ckpt/checkpoint-450 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-ksample404-speed-checkpoint-450 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-ksample422-speed_ckpt/checkpoint-200 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Init-G64-eval-ksample422-speed-checkpoint-200 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval_ckpt/checkpoint-650 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval_ckpt-checkpoint-650 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval_ckpt/checkpoint-650 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval_ckpt-checkpoint-650-h20llm \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval_ckpt/checkpoint-750 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval_ckpt-checkpoint-750 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-4,64,64,64,4,4_ckpt/checkpoint-450 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/grpo-1B-Init-G64-eval-4,64,64,64,4,4_ckpt-checkpoint-450 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Init-G64-eval-4,64,64,64,4,4_ckpt/checkpoint-650 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/grpo-1B-Init-G64-eval-4,64,64,64,4,4_ckpt-checkpoint-650 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

================
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval_ckpt/checkpoint-650 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval_ckpt-checkpoint-650-h20llm \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0



python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4_ckpt/checkpoint-450 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4_ckpt-checkpoint-450 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4_ckpt/checkpoint-550 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4_ckpt-checkpoint-550 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4_ckpt/checkpoint-700 \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/geneval-grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4_ckpt-checkpoint-700 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

生成16张 训练集 
python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path janus/outputs/grpo-7B-Soft-0alpha0-G8-eval-4,16,16,16,4,4_ckpt/checkpoint-400 \
  --metadata-jsonl janus/data/geneval_train_metadata.jsonl \
  --output-dir janus/visualize/trainset-geneval-grpo-7B-Soft-0alpha0-G8-eval-4,16,16,16,4,4-checkpoint-400-num16 \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 16 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0

 python janus/src/gcpo/src/infer/inference_geneval.py batch \
  --model-path checkpoints/STAGE/geneval_ours \
  --metadata-jsonl third_party/geneval/prompts/evaluation_metadata.jsonl \
  --output-dir janus/visualize/STAGE-geneval_ours \
  --dtype bfloat16 --temperature 1.0 --cfg 5.0 \
  --num-images 4 --image-tokens 576 --img-size 384 --patch 16 \
  --seed 0 
'''