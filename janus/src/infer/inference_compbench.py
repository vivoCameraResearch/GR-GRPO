#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Janus-Pro inference_eval for T2I-CompBench (Stable Diffusion inference_eval.py equivalent)

- Read prompts from a txt file (e.g., ../examples/dataset/color_val.txt)
- For each prompt, run n_iter iterations; each iteration generates batch_size images
- Save images into outdir/samples with suffix _{question_id:06d}.png (question_id = running base_count)
- Optional grid saving like the diffusion baseline

Example:
python inference_eval_janus.py \
  --model_path /path/to/Janus-Pro-1B \
  --from_file  ../examples/dataset/color_val.txt \
  --outdir     ../examples \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0
"""

import argparse
import os
import re
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm, trange
from transformers import AutoModelForCausalLM

# Janus
from janus.models import MultiModalityCausalLM, VLChatProcessor


# -----------------------------
# CLI
# -----------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", type=str, required=True, help="Path to Janus-Pro-1B/7B (HF dir or local)")
    p.add_argument("--from_file", type=str, default="../examples/dataset/color_val.txt",
                   help="Load prompts from this file (CompBench split txt)")
    p.add_argument("--prompt", type=str, default=None,
                   help="If set, ignore --from_file and generate only for this prompt")
    p.add_argument("--n_iter", type=int, default=10, help="Number of iterations per prompt")
    p.add_argument("--batch_size", type=int, default=1, help="Images per iteration for each prompt")
    p.add_argument("--outdir", type=str, default="../examples", help="Dir to write results to (will create samples/)")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--cfg", type=float, default=5.0)

    # Janus-specific generation shape
    p.add_argument("--image_tokens", type=int, default=576, help="image_token_num_per_image (default 576 for 384x384)")
    p.add_argument("--img_size", type=int, default=384)
    p.add_argument("--patch", type=int, default=16)

    # Seed policy (aligned to diffusion script: seed for iteration n is seed_base + n)
    p.add_argument("--seed", type=int, default=42, help="Base seed; iteration n uses seed_base+n")

    # Optional grid like diffusion baseline
    p.add_argument("--save_grid", action="store_true", help="Save prompt grid images into outdir/")
    p.add_argument("--max_name_len", type=int, default=160, help="Max prompt prefix length in filename")

    return p.parse_args()


# -----------------------------
# Helpers
# -----------------------------
def _torch_dtype(dtype: str):
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float16":
        return torch.float16
    return torch.float32


def sanitize_prefix(s: str, max_len: int = 160) -> str:
    # Make filenames safe (important if prompts contain slashes, quotes, etc.)
    s = re.sub(r'[\\/:*?"<>|]', "_", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > max_len:
        s = s[:max_len].rstrip()
    return s


def image_grid(imgs: List[Image.Image], rows: int, cols: int) -> Image.Image:
    assert len(imgs) == rows * cols
    w, h = imgs[0].size
    grid = Image.new("RGB", size=(cols * w, rows * h))
    for i, img in enumerate(imgs):
        grid.paste(img, box=(i % cols * w, i // cols * h))
    return grid


def count_existing_images(folder: str) -> int:
    if not os.path.isdir(folder):
        return 0
    exts = (".png", ".jpg", ".jpeg", ".webp")
    return sum(1 for fn in os.listdir(folder) if fn.lower().endswith(exts))


def set_global_seed(seed: Optional[int]):
    if seed is None:
        return
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Janus wrapper
# -----------------------------
class JanusTxt2Img:
    def __init__(
        self,
        model_path: str,
        device: str,
        dtype: str,
        temperature: float,
        cfg_weight: float,
        image_token_num_per_image: int,
        img_size: int,
        patch_size: int,
    ):
        self.model_path = model_path
        self.device = device
        self.dtype = dtype
        self.temperature = temperature
        self.cfg_weight = cfg_weight
        self.image_token_num_per_image = image_token_num_per_image
        self.img_size = img_size
        self.patch_size = patch_size

        # Processor
        self.vl_chat_processor: VLChatProcessor = VLChatProcessor.from_pretrained(model_path)
        self.tokenizer = self.vl_chat_processor.tokenizer

        # Model
        self.mmgpt: MultiModalityCausalLM = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.mmgpt = self.mmgpt.to(_torch_dtype(dtype)).to(device)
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
        return sft_format + self.vl_chat_processor.image_start_tag

    @torch.inference_mode()
    def sample_uint8(
        self,
        prompt_text: str,
        num_images: int,
        seed: Optional[int],
        temperature: Optional[float] = None,
        cfg_weight: Optional[float] = None,
    ) -> np.ndarray:
        """
        Return uint8 images: [B, H, W, C].
        Sampling loop mirrors your Janus CFG cond/uncond duplication approach.
        """
        if temperature is None:
            temperature = self.temperature
        if cfg_weight is None:
            cfg_weight = self.cfg_weight

        set_global_seed(seed)

        prompt = self._build_prompt(prompt_text)

        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.LongTensor(input_ids)

        # CFG duplication: [cond, uncond, cond, uncond, ...]
        tokens = torch.zeros((num_images * 2, len(input_ids)), dtype=torch.long, device=self.device)
        for i in range(num_images * 2):
            tokens[i, :] = input_ids
            if i % 2 != 0:
                tokens[i, 1:-1] = self.vl_chat_processor.pad_id

        inputs_embeds = self.mmgpt.language_model.get_input_embeddings()(tokens)

        img_tok = self.image_token_num_per_image
        generated_tokens = torch.zeros((num_images, img_tok), dtype=torch.long, device=self.device)

        past_kv = None
        for step in range(img_tok):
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
            probs = torch.softmax(logits / max(1e-6, float(temperature)), dim=-1)

            next_token = torch.multinomial(probs, num_samples=1)  # [num_images, 1]
            generated_tokens[:, step] = next_token.squeeze(1)

            # feed same sampled token to cond/uncond rows
            next_token_dual = torch.cat([next_token, next_token], dim=1).reshape(-1)
            img_embeds = self.mmgpt.prepare_gen_img_embeds(next_token_dual)
            inputs_embeds = img_embeds.unsqueeze(1)

        H = self.img_size // self.patch_size
        dec = self.mmgpt.gen_vision_model.decode_code(
            generated_tokens.to(dtype=torch.int),
            shape=[num_images, 8, H, H],
        )
        dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)  # B,H,W,C in [-1,1]
        dec = np.clip((dec + 1.0) / 2.0 * 255.0, 0, 255).astype(np.uint8)
        return dec


# -----------------------------
# Main
# -----------------------------
def main():
    opt = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = JanusTxt2Img(
        model_path=opt.model_path,
        device=device,
        dtype=opt.dtype,
        temperature=opt.temperature,
        cfg_weight=opt.cfg,
        image_token_num_per_image=opt.image_tokens,
        img_size=opt.img_size,
        patch_size=opt.patch,
    )

    outpath = opt.outdir
    os.makedirs(outpath, exist_ok=True)
    sample_path = os.path.join(outpath, "samples")
    os.makedirs(sample_path, exist_ok=True)

    # base_count controls the last-6-digit suffix (_000000) which CompBench eval scripts commonly parse as question_id
    base_count = count_existing_images(sample_path)
    grid_count = count_existing_images(outpath)  # coarse; only used if save_grid

    # Prepare prompts
    if opt.prompt is not None:
        data = [opt.batch_size * [opt.prompt]]
    else:
        print(f"reading prompts from {opt.from_file}")
        with open(opt.from_file, "r", encoding="utf-8") as f:
            lines = f.read().splitlines()
        # same parsing as diffusion baseline: take first tab-separated field
        lines = [ln.strip("\n").split("\t")[0] for ln in lines if ln.strip()]
        data = [opt.batch_size * [d] for d in lines]

    # Inference
    for prompts in tqdm(data, desc="data"):
        # diffusion baseline treats prompts as list; prompts[0] is the canonical prompt string
        prompt0 = prompts[0]
        prefix = sanitize_prefix(prompt0, max_len=opt.max_name_len)

        images_for_grid: List[Image.Image] = []

        # diffusion baseline uses seed 42 for the first sampling, then 42+n+1 afterwards
        # equivalently: iteration n uses seed_base + n
        for n in trange(opt.n_iter, desc="Sampling"):
            seed_n = opt.seed + n
            imgs = backend.sample_uint8(
                prompt_text=prompt0,
                num_images=opt.batch_size,
                seed=seed_n,
                temperature=opt.temperature,
                cfg_weight=opt.cfg,
            )

            for i in range(opt.batch_size):
                fn = f"{prefix}_{base_count:06d}.png"
                save_path = os.path.join(sample_path, fn)
                img_pil = Image.fromarray(imgs[i])
                img_pil.save(save_path)
                images_for_grid.append(img_pil)
                base_count += 1

        if opt.save_grid:
            grid = image_grid(images_for_grid, rows=opt.n_iter, cols=opt.batch_size)
            grid.save(os.path.join(outpath, f"{prefix}-grid-{grid_count:05d}.png"))
            grid_count += 1

    print(f"Done. Images saved to: {sample_path}")


if __name__ == "__main__":
    main()



'''
cd janus
export CUDA_VISIBLE_DEVICES=
conda activate trans450vllm

2
python generate_txt2img_compbench.py \
  --model_path checkpoints/Janus-Pro-1B \
  --from_file  third_party/T2I-CompBench/examples/dataset/color_val.txt \
  --outdir     janus/results/CompBench_color \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0

3
python generate_txt2img_compbench.py \
  --model_path checkpoints/Janus-Pro-1B \
  --from_file  third_party/T2I-CompBench/examples/dataset/shape_val.txt \
  --outdir     janus/results/CompBench_shape \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0

4
python generate_txt2img_compbench.py \
  --model_path checkpoints/Janus-Pro-1B \
  --from_file  third_party/T2I-CompBench/examples/dataset/texture_val.txt \
  --outdir     janus/results/CompBench_texture \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0

5
python generate_txt2img_compbench.py \
  --model_path checkpoints/Janus-Pro-1B \
  --from_file  third_party/T2I-CompBench/examples/dataset/spatial_val.txt \
  --outdir     janus/results/CompBench_spatial \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0

6
python generate_txt2img_compbench.py \
  --model_path checkpoints/Janus-Pro-1B \
  --from_file  third_party/T2I-CompBench/examples/dataset/non_spatial_val.txt \
  --outdir     janus/results/CompBench_non_spatial \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0

7
python generate_txt2img_compbench.py \
  --model_path checkpoints/Janus-Pro-1B \
  --from_file  third_party/T2I-CompBench/examples/dataset/complex_val.txt \
  --outdir     janus/results/CompBench_complex \
  --n_iter 10 --batch_size 1 \
  --seed 42 --dtype bfloat16 --temperature 1.0 --cfg 5.0
'''