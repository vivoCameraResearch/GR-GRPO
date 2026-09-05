#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''
deqa是通过单卡ip通信，启动代码在third_party/reward-server/app_deqa.py
deqa结果需要*5  

unireward在 sglang 虚拟环境中，需要先指定卡启动
python -m sglang.launch_server \
  --model-path checkpoints/UnifiedReward-7b-v1.5 \
  --api-key unireward \
  --port 17140 \
  --chat-template chatml-llava \
  --enable-p2p-check \
  --mem-fraction-static 0.85
unireward评测很慢，建议单独评测，且单独评测时指定一个新的输出路径--out-dir


'''

import os, json, argparse, time, io, base64, re
from typing import Any, Dict, List, Optional
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn

def pil_open_rgb(path: str) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    return im.convert("RGB")

def safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")

def safe_max(xs: List[float]) -> float:
    return float(np.max(xs)) if xs else float("nan")

def load_results_jsonl(path: str) -> List[Dict[str, Any]]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line))
    return out

# ---------- HPS local scorer ----------
class HPSv21Local:
    def __init__(self, hps_ckpt_path: str='checkpoints/HPSv2/HPS_v2.1_compressed.pt', clip_bin_path: str='checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin', device: str = "cuda"):
        from hpsv2.src.open_clip import create_model_and_transforms, get_tokenizer
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        model, _, preprocess = create_model_and_transforms(
            "ViT-H-14",
            pretrained=clip_bin_path,   # local open_clip_pytorch_model.bin
            precision="fp32",
            device=device,
            jit=False,
            output_dict=True,
            with_score_predictor=False,
            with_region_predictor=False,
        )

        ckpt = torch.load(hps_ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict, strict=True)

        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()

        self.model = model
        self.preprocess = preprocess
        self.tokenizer = get_tokenizer("ViT-H-14")

    def _scaled(self, out: dict, cos: torch.Tensor) -> torch.Tensor:
        scale = out.get("logit_scale", None)
        if scale is None and hasattr(self.model, "logit_scale"):
            scale = self.model.logit_scale
        if scale is None:
            return cos
        if not isinstance(scale, torch.Tensor):
            scale = torch.tensor(float(scale), device=cos.device)
        scale = scale.flatten()[0]
        # raw logit_scale is usually ~4-5; exp -> ~50-150
        if float(scale.detach().cpu()) < 10.0:
            scale = scale.exp()
        return cos * scale

    @torch.inference_mode()
    def score(self, prompt: str, image_paths: List[str]) -> List[float]:
        ims = [pil_open_rgb(p) for p in image_paths]
        img_t = torch.stack([self.preprocess(im) for im in ims], dim=0).to(self.device)
        txt_t = self.tokenizer([prompt] * len(ims))
        if hasattr(txt_t, "to"):
            txt_t = txt_t.to(self.device)

        if str(self.device).startswith("cuda"):
            autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            class _Null:
                def __enter__(self): return None
                def __exit__(self, *args): return False
            autocast_ctx = _Null()

        with autocast_ctx:
            out = self.model(img_t, txt_t)
            cos = (out["image_features"] * out["text_features"]).sum(dim=-1)
            s = self._scaled(out, cos)

        return s.float().cpu().tolist()



class PickScoreLocal:
    """
    PickScore = exp(logit_scale) * cosine(text_emb, image_emb)
    需要两个本地目录：
      - pickscore_model_path: yuvalkirstain/PickScore_v1
      - pickscore_clip_path:  laion/CLIP-ViT-H-14-laion2B-s32B-b79K (processor/backbone)
    """
    def __init__(self, pickscore_model_path: str, pickscore_clip_path: str, device: str = "cuda"):
        from transformers import AutoProcessor, AutoModel

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        self.processor = AutoProcessor.from_pretrained(pickscore_clip_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(pickscore_model_path, local_files_only=True).eval().to(device)

    @torch.inference_mode()
    def score_batch(self, prompts: List[str], image_paths: List[str]) -> List[float]:
        assert len(prompts) == len(image_paths)
        images = [pil_open_rgb(p) for p in image_paths]

        image_inputs = self.processor(
            images=images, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)
        text_inputs = self.processor(
            text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt"
        ).to(self.device)

        img_emb = self.model.get_image_features(**image_inputs)
        img_emb = img_emb / torch.norm(img_emb, dim=-1, keepdim=True)

        txt_emb = self.model.get_text_features(**text_inputs)
        txt_emb = txt_emb / torch.norm(txt_emb, dim=-1, keepdim=True)

        scores = self.model.logit_scale.exp() * torch.sum(txt_emb * img_emb, dim=-1)
        return scores.detach().float().cpu().tolist()


class AestheticLocal:
    """
    LAION aesthetic predictor: linear head on CLIP ViT-L/14 image embedding (768-d)
    需要：
      - clip_path: openai/clip-vit-large-patch14 的本地目录
      - head_path: sa_0_4_vit_l_14_linear.pth 的本地文件
    """
    def __init__(self, clip_path: str, head_path: str, device: str = "cuda"):
        from transformers import CLIPProcessor, CLIPModel

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        self.clip_processor = CLIPProcessor.from_pretrained(clip_path, local_files_only=True)
        self.clip_model = CLIPModel.from_pretrained(clip_path, local_files_only=True).eval().to(device)

        if head_path is None or not os.path.exists(head_path):
            raise FileNotFoundError(f"Aesthetic head not found: {head_path}")

        self.head = nn.Linear(768, 1)
        state = torch.load(head_path, map_location="cpu")
        self.head.load_state_dict(state)
        self.head.eval().to(device)

    @torch.inference_mode()
    def score_batch(self, image_paths: List[str], batch_size: int = 16) -> List[float]:
        scores: List[float] = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i+batch_size]
            images = [pil_open_rgb(p) for p in batch]
            inputs = self.clip_processor(images=images, return_tensors="pt").to(self.device)
            img_feat = self.clip_model.get_image_features(**inputs)
            img_feat = img_feat / torch.norm(img_feat, dim=-1, keepdim=True)
            s = self.head(img_feat).squeeze(-1)
            scores.extend(s.detach().float().cpu().tolist())
        return scores

class ImageRewardLocal:
    """
    ImageReward 官方调用是 reward.load("ImageReward-v1.0")。
    这个库通常会从 HF cache 找模型。离线请提前下载并设置 HF_HUB_OFFLINE=1。
    """
    def __init__(self, ckpt_dir: str, device: str = "cuda"):
        import ImageReward as RM

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = device

        ckpt_path = os.path.join(ckpt_dir, "ImageReward.pt")
        med_cfg   = os.path.join(ckpt_dir, "med_config.json")
        assert os.path.isfile(ckpt_path), f"Missing {ckpt_path}"
        assert os.path.isfile(med_cfg),   f"Missing {med_cfg}"

        # 关键：name 传本地 pt 路径；med_config 传本地 json 路径
        self.model = RM.load(
            ckpt_path,
            device=self.device,
            download_root=ckpt_dir,   # 可留着（但不会触发下载）
            med_config=med_cfg,       # 防止去 hf_hub_download
        )

    @torch.inference_mode()
    def score_batch(self, prompts: List[str], image_paths: List[str]) -> List[float]:
        out = []
        for p, img in zip(prompts, image_paths):
            out.append(float(self.model.score(p, img)))
        return out

class UnifiedRewardHTTP:
    """
    UnifiedReward via sglang OpenAI-compatible endpoint.
    Returns per-image score = (alignment+coherence+style)/3 in [1,5] (通常是这个量纲).
    """
    def __init__(self, url: str, api_key: str, model_name: str = "unireward", timeout: int = 180):
        import requests
        self.url = url
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout
        self.sess = requests.Session()

        self.system_prompt = (
            "You are a strict reward model for text-to-image generation. "
            "Given a prompt and an image, rate the image on three dimensions: "
            "alignment, coherence, style. Each is a continuous score from 1 to 5. "
            "Return ONLY a JSON object: {\"alignment\": <float>, \"coherence\": <float>, \"style\": <float>}."
        )

    def _to_data_url_png(self, image_path: str) -> str:
        im = pil_open_rgb(image_path)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def _extract_json(self, text: str) -> Dict[str, float]:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if not m:
            raise ValueError(f"UnifiedReward output not JSON: {text[:200]}")
        obj = json.loads(m.group(0))
        return {
            "alignment": float(obj["alignment"]),
            "coherence": float(obj["coherence"]),
            "style": float(obj["style"]),
        }

    def score_one(self, prompt: str, image_path: str) -> Dict[str, float]:
        img_url = self._to_data_url_png(image_path)
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": f"PROMPT:\n{prompt}"},
                    {"type": "image_url", "image_url": {"url": img_url}},
                ]},
            ],
            "temperature": 0,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        r = self.sess.post(self.url, json=payload, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        return self._extract_json(text)

    def score_group(self, prompt: str, image_paths: List[str]) -> Dict[str, List[float]]:
        align, coh, style, mean = [], [], [], []
        for pth in image_paths:
            d = self.score_one(prompt, pth)
            a, c, s = d["alignment"], d["coherence"], d["style"]
            align.append(a); coh.append(c); style.append(s)
            mean.append((a + c + s) / 3.0)
        return {"mean": mean, "alignment": align, "coherence": coh, "style": style}


class DeQA:
    """
    DeQA via local HTTP (reward-server style).
    Input: JPEG bytes list -> Output: scores list (usually normalized or raw depending on server).
    """
    def __init__(self, url: str = "http://127.0.0.1:18086", timeout: int = 600):
        import requests
        from requests.adapters import HTTPAdapter, Retry

        self.url = url
        self.timeout = timeout
        sess = requests.Session()
        retries = Retry(total=10, backoff_factor=0.5, status_forcelist=[500,502,503,504], allowed_methods=False)
        sess.mount("http://", HTTPAdapter(max_retries=retries))
        self.sess = sess

    def score_batch(self, image_paths: List[str], batch_size: int = 64) -> List[float]:
        import pickle
        out_scores: List[float] = []
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i+batch_size]
            jpeg_images: List[bytes] = []
            for p in batch:
                im = pil_open_rgb(p)
                buf = io.BytesIO()
                im.save(buf, format="JPEG")
                jpeg_images.append(buf.getvalue())

            payload = pickle.dumps({"images": jpeg_images})
            r = self.sess.post(self.url, data=payload, timeout=self.timeout)
            r.raise_for_status()
            data = pickle.loads(r.content)
            out_scores.extend([float(x) for x in data["outputs"]])
        return out_scores



# ---------- DeQA local scorer ----------
# import builtins

# def _patch_deqa_remote_symbols():
#     """
#     Patch DeQA-Score-Mix3 remote-code incompatibilities.

#     Key fix here:
#     - Monkey-patch transformers.models.llama.modeling_llama.LlamaMLP to a compat MLP
#       that does NOT require config.mlp_bias (because MPLUGOwl2Config lacks it).
#     """

#     # ---- logger with warning_once ----
#     try:
#         from transformers.utils import logging as hf_logging
#         builtins.logger = hf_logging.get_logger("DeQA-Score-Mix3")
#     except Exception:
#         class _DummyLogger:
#             def warning_once(self, *a, **k): pass
#             def warning(self, *a, **k): pass
#         builtins.logger = _DummyLogger()

#     # ---- Cache / outputs used in type hints ----
#     try:
#         from transformers.cache_utils import Cache, DynamicCache, StaticCache
#     except Exception:
#         Cache, DynamicCache, StaticCache = object, object, object
#     builtins.Cache = Cache
#     builtins.DynamicCache = DynamicCache
#     builtins.StaticCache = StaticCache

#     try:
#         from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
#     except Exception:
#         BaseModelOutputWithPast, CausalLMOutputWithPast = object, object
#     builtins.BaseModelOutputWithPast = BaseModelOutputWithPast
#     builtins.CausalLMOutputWithPast = CausalLMOutputWithPast

#     # ---- CrossEntropyLoss used in forward(labels) ----
#     try:
#         from torch.nn import CrossEntropyLoss
#         builtins.CrossEntropyLoss = CrossEntropyLoss
#     except Exception:
#         pass

#     # ---- Compat implementations (RoPE + rotary + MLP + RMSNorm) ----
#     import torch
#     from torch import nn

#     def _rotate_half(x: torch.Tensor) -> torch.Tensor:
#         x1 = x[..., : x.shape[-1] // 2]
#         x2 = x[..., x.shape[-1] // 2 :]
#         return torch.cat((-x2, x1), dim=-1)

#     def _apply_rotary_pos_emb(q, k, cos, sin, position_ids):
#         # q,k: [bs, heads, seq, dim]
#         # cos,sin: [seq_len, dim]
#         # position_ids: [bs, seq]
#         cos = cos[position_ids]  # [bs, seq, dim]
#         sin = sin[position_ids]  # [bs, seq, dim]
#         cos = cos.unsqueeze(1)   # [bs, 1, seq, dim]
#         sin = sin.unsqueeze(1)
#         q = (q * cos) + (_rotate_half(q) * sin)
#         k = (k * cos) + (_rotate_half(k) * sin)
#         return q, k

#     def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
#         if n_rep == 1:
#             return hidden_states
#         bs, kv_heads, slen, dim = hidden_states.shape
#         hidden_states = hidden_states[:, :, None, :, :].expand(bs, kv_heads, n_rep, slen, dim)
#         return hidden_states.reshape(bs, kv_heads * n_rep, slen, dim)

#     class CompatLlamaRotaryEmbedding(nn.Module):
#         """
#         Compatible with BOTH:
#         - LlamaRotaryEmbedding(dim, max_position_embeddings=..., base=...)
#         - LlamaRotaryEmbedding(config=...)
#         Returns (cos, sin) with shape [seq_len, dim].
#         """
#         def __init__(self, dim=None, max_position_embeddings=2048, base=10000, config=None, device=None, **kwargs):
#             super().__init__()

#             if config is not None:
#                 # transformers-style call: LlamaRotaryEmbedding(config=...)
#                 # derive dim / max_pos / base from config
#                 hidden = int(getattr(config, "hidden_size"))
#                 n_heads = int(getattr(config, "num_attention_heads"))
#                 dim = hidden // n_heads
#                 max_position_embeddings = int(getattr(config, "max_position_embeddings", max_position_embeddings))
#                 base = float(getattr(config, "rope_theta", base))

#             assert dim is not None, "CompatLlamaRotaryEmbedding requires `dim` or `config`."

#             self.dim = int(dim)
#             self.max_pos = int(max_position_embeddings)
#             self.base = float(base)

#             inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
#             self.register_buffer("inv_freq", inv_freq, persistent=False)

#         def forward(self, x, position_ids=None, seq_len=None):
#             # some transformers versions pass position_ids; we ignore it and return full cos/sin
#             if seq_len is None:
#                 seq_len = x.shape[-2]
#             t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
#             freqs = torch.outer(t, self.inv_freq)          # [seq, dim/2]
#             emb = torch.cat([freqs, freqs], dim=-1)        # [seq, dim]
#             cos = emb.cos().to(dtype=x.dtype)
#             sin = emb.sin().to(dtype=x.dtype)
#             return cos, sin

#     class CompatLlamaLinearScalingRotaryEmbedding(CompatLlamaRotaryEmbedding):
#         def __init__(self, dim=None, max_position_embeddings=2048, scaling_factor=1.0, base=10000, config=None, device=None, **kwargs):
#             # if config is provided, try to read scaling_factor from config.rope_scaling
#             if config is not None:
#                 rs = getattr(config, "rope_scaling", None)
#                 if isinstance(rs, dict):
#                     scaling_factor = float(rs.get("factor", scaling_factor))
#             super().__init__(dim=dim, max_position_embeddings=max_position_embeddings, base=base, config=config, device=device, **kwargs)
#             self.scaling_factor = float(scaling_factor)

#         def forward(self, x, position_ids=None, seq_len=None):
#             if seq_len is None:
#                 seq_len = x.shape[-2]
#             t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype) / self.scaling_factor
#             freqs = torch.outer(t, self.inv_freq)
#             emb = torch.cat([freqs, freqs], dim=-1)
#             cos = emb.cos().to(dtype=x.dtype)
#             sin = emb.sin().to(dtype=x.dtype)
#             return cos, sin


#     class CompatLlamaDynamicNTKScalingRotaryEmbedding(CompatLlamaRotaryEmbedding):
#         # pragmatic: make it behave like linear scaling (usually rope_scaling not enabled for DeQA anyway)
#         def __init__(self, dim=None, max_position_embeddings=2048, scaling_factor=1.0, base=10000, config=None, device=None, **kwargs):
#             if config is not None:
#                 rs = getattr(config, "rope_scaling", None)
#                 if isinstance(rs, dict):
#                     scaling_factor = float(rs.get("factor", scaling_factor))
#             super().__init__(dim=dim, max_position_embeddings=max_position_embeddings, base=base, config=config, device=device, **kwargs)
#             self.scaling_factor = float(scaling_factor)

#         def forward(self, x, position_ids=None, seq_len=None):
#             if seq_len is None:
#                 seq_len = x.shape[-2]
#             t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype) / self.scaling_factor
#             freqs = torch.outer(t, self.inv_freq)
#             emb = torch.cat([freqs, freqs], dim=-1)
#             cos = emb.cos().to(dtype=x.dtype)
#             sin = emb.sin().to(dtype=x.dtype)
#             return cos, sin

#     class CompatLlamaRMSNorm(nn.Module):
#         def __init__(self, hidden_size: int, eps: float = 1e-6):
#             super().__init__()
#             self.weight = nn.Parameter(torch.ones(hidden_size))
#             self.eps = eps

#         def forward(self, x: torch.Tensor) -> torch.Tensor:
#             var = x.pow(2).mean(-1, keepdim=True)
#             x = x * torch.rsqrt(var + self.eps)
#             return x * self.weight

#     class CompatLlamaMLP(nn.Module):
#         """LLaMA MLP that does NOT depend on config.mlp_bias."""
#         def __init__(self, config):
#             super().__init__()
#             hidden = int(config.hidden_size)
#             inter = int(getattr(config, "intermediate_size", 4 * hidden))
#             # bias=False to avoid needing config.mlp_bias
#             self.gate_proj = nn.Linear(hidden, inter, bias=False)
#             self.up_proj = nn.Linear(hidden, inter, bias=False)
#             self.down_proj = nn.Linear(inter, hidden, bias=False)
#             self.act = nn.SiLU()

#         def forward(self, x: torch.Tensor) -> torch.Tensor:
#             return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))

#     # ---- Inject into builtins (covers NameError cases) ----
#     builtins.apply_rotary_pos_emb = _apply_rotary_pos_emb
#     builtins.repeat_kv = _repeat_kv
#     builtins.LlamaRotaryEmbedding = CompatLlamaRotaryEmbedding
#     builtins.LlamaLinearScalingRotaryEmbedding = CompatLlamaLinearScalingRotaryEmbedding
#     builtins.LlamaDynamicNTKScalingRotaryEmbedding = CompatLlamaDynamicNTKScalingRotaryEmbedding
#     builtins.LlamaRMSNorm = CompatLlamaRMSNorm
#     builtins.LlamaMLP = CompatLlamaMLP

#     # ---- CRITICAL: monkey-patch transformers llama module so `import *` pulls compat MLP ----
#     try:
#         import transformers.models.llama.modeling_llama as ll
#         ll.LlamaMLP = CompatLlamaMLP
#         ll.LlamaRMSNorm = CompatLlamaRMSNorm

#         # optional: keep rotary functions consistent
#         ll.apply_rotary_pos_emb = _apply_rotary_pos_emb
#         ll.repeat_kv = _repeat_kv

#         # optional: patch rotary embedding names too (in case they are imported by __all__)
#         ll.LlamaRotaryEmbedding = CompatLlamaRotaryEmbedding
#         ll.LlamaLinearScalingRotaryEmbedding = CompatLlamaLinearScalingRotaryEmbedding
#         ll.LlamaDynamicNTKScalingRotaryEmbedding = CompatLlamaDynamicNTKScalingRotaryEmbedding
#     except Exception:
#         pass

#     # ---- flash-attn names: loud stubs so you know if it hits that path ----
#     def _unavailable(*args, **kwargs):
#         raise RuntimeError(
#             "DeQA remote-code attempted to use flash-attn helpers. "
#             "Load DeQA with attn_implementation='eager' OR install flash-attn stack."
#         )
#     for name in ["flash_attn_func", "flash_attn_varlen_func", "pad_input", "unpad_input", "index_first_axis", "is_flash_attn_greater_or_equal_2_10"]:
#         if not hasattr(builtins, name):
#             setattr(builtins, name, _unavailable)


# class DeQALocal:
#     def __init__(self, model_path: str, dtype: str = "float16"):

#         _patch_deqa_remote_symbols()
#         # -------------------------------------------------------------------------

#         import torch
#         from transformers import AutoModelForCausalLM

#         torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16
#         kwargs = dict(
#             trust_remote_code=True,
#             torch_dtype=torch_dtype,
#             device_map="auto",
#             # 如果你想避免 flash-attn 之类问题，也可加：
#             # attn_implementation="eager",
#         )
#         try:
#             self.model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, **kwargs)
#             # self.model = AutoModelForCausalLM.from_pretrained(
#             # model_path,
#             # trust_remote_code=True,
#             # attn_implementation="eager",
#             # torch_dtype=torch.float16,
#             # device_map="auto",
#             # )
#         except TypeError:
#             self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)

#         self.model.eval()

#     @torch.inference_mode()
#     def score_batch(self, image_paths: List[str]) -> List[float]:
#         out = []
#         for p in image_paths:
#             s = self.model.score([pil_open_rgb(p)])  # [1,5]
#             if isinstance(s, (list, tuple)): out.append(float(s[0]))
#             else: out.append(float(s))
#         return out

# 其它指标（PickScore/ImageReward/Aesthetic/UniReward）你可以复用你现有的类；
# 这里略去，只保留接口占位，避免你当前先跑 HPS/DeQA 时被联网影响。

def main():
    ap = argparse.ArgumentParser("Score DrawBench images (no generation)")
    ap.add_argument("--results-jsonl", required=True, type=str, help="OUT/results.jsonl from generate stage")
    ap.add_argument("--out-dir", required=True, type=str)

    ap.add_argument("--enable-hps", action="store_true")
    ap.add_argument("--hps-ckpt", type=str, default=None)
    ap.add_argument("--hps-clip-bin", type=str, default=None)
    
    ap.add_argument("--enable-pickscore", action="store_true")
    ap.add_argument("--pickscore-model", type=str, default=None,
                    help="Local dir of yuvalkirstain/PickScore_v1")
    ap.add_argument("--pickscore-clip", type=str, default=None,
                    help="Local dir of laion/CLIP-ViT-H-14-laion2B-s32B-b79K")

    ap.add_argument("--enable-imagereward", action="store_true")
    ap.add_argument("--imagereward-ckpt", type=str, default=None)

    ap.add_argument("--enable-aesthetic", action="store_true")
    ap.add_argument("--aesthetic-clip", type=str, default=None,
                    help="Local dir of openai/clip-vit-large-patch14")
    ap.add_argument("--aesthetic-head", type=str, default=None,
                    help="Local path of sa_0_4_vit_l_14_linear.pth")
    
    ap.add_argument("--enable-unireward", action="store_true")
    ap.add_argument("--unireward-url", type=str, default="http://127.0.0.1:17140/v1/chat/completions")
    ap.add_argument("--unireward-key", type=str, default="unireward")
    ap.add_argument("--unireward-model", type=str, default="unireward")

    ap.add_argument("--enable-deqa", action="store_true")
    # ap.add_argument("--deqa-path", type=str, default=None)
    ap.add_argument("--deqa-url", type=str, default="http://127.0.0.1:18086")
    ap.add_argument("--deqa-dtype", default="float16", choices=["float16","bfloat16"])


    ap.add_argument("--num-images", type=int, default=None, help="optional: truncate to first K images per prompt")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    records = load_results_jsonl(args.results_jsonl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hps = None
    if args.enable_hps:
        assert args.hps_ckpt and args.hps_clip_bin, "Need --hps-ckpt and --hps-clip-bin"
        hps = HPSv21Local(args.hps_ckpt, args.hps_clip_bin, device=device)

    deqa = None
    if args.enable_deqa:
        assert args.deqa_url, "Need --deqa-url"
        deqa = DeQA(args.deqa_url)

    pick = None
    if args.enable_pickscore:
        assert args.pickscore_model and args.pickscore_clip, "Need --pickscore-model and --pickscore-clip"
        pick = PickScoreLocal(args.pickscore_model, args.pickscore_clip, device=device)

    imagereward = None
    if args.enable_imagereward:
        imagereward = ImageRewardLocal(args.imagereward_ckpt)

    aest = None
    if args.enable_aesthetic:
        assert args.aesthetic_clip and args.aesthetic_head, "Need --aesthetic-clip and --aesthetic-head"
        aest = AestheticLocal(args.aesthetic_clip, args.aesthetic_head, device=device)

    ur = None
    if args.enable_unireward:
        ur = UnifiedRewardHTTP(args.unireward_url, args.unireward_key, model_name=args.unireward_model)

    exp_name = args.results_jsonl.split('/')[-2]
    scores_path = os.path.join(args.out_dir, exp_name+"_scores.jsonl")
    summary_path = os.path.join(args.out_dir, exp_name+"_summary.json")

    agg = {
        "hps_mean": [], "hps_best": [],
        "deqa_mean": [], "deqa_best": [],
        "pick_mean": [], "pick_best": [],
        "ir_mean": [], "ir_best": [],
        "aest_mean": [], "aest_best": [],
        "ur_mean": [], "ur_best": [],
        "ur_align_mean": [], "ur_coh_mean": [], "ur_style_mean": [],
        "ur_align_best": [], "ur_coh_best": [], "ur_style_best": [],
    }

    t0 = time.time()
    with open(scores_path, "w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            prompt = rec["prompt"]
            img_paths = rec["image_paths"]
            if args.num_images is not None:
                img_paths = img_paths[: args.num_images]

            out = {"index": rec["index"], "id": rec.get("id"), "prompt": prompt, "image_paths": img_paths}

            if hps is not None:
                s = hps.score(prompt, img_paths)
                out["hpsv2.1"] = s
                agg["hps_mean"].append(safe_mean(s))
                agg["hps_best"].append(safe_max(s))

            if deqa is not None:
                s = deqa.score_batch(img_paths)
                out["deqa"] = s
                agg["deqa_mean"].append(safe_mean(s))
                agg["deqa_best"].append(safe_max(s))

            prompt_k = [prompt] * len(img_paths)

            if pick is not None:
                s = pick.score_batch(prompt_k, img_paths)
                out["pickscore"] = s
                agg["pick_mean"].append(safe_mean(s))
                agg["pick_best"].append(safe_max(s))

            if imagereward is not None:
                s = imagereward.score_batch(prompt_k, img_paths)
                out["imagereward"] = s
                agg["ir_mean"].append(safe_mean(s))
                agg["ir_best"].append(safe_max(s))

            if aest is not None:
                s = aest.score_batch(img_paths)
                out["aesthetic"] = s
                agg["aest_mean"].append(safe_mean(s))
                agg["aest_best"].append(safe_max(s))

            if ur is not None:
                d = ur.score_group(prompt, img_paths)
                out["unireward"] = d["mean"]
                out["unireward_alignment"] = d["alignment"]
                out["unireward_coherence"] = d["coherence"]
                out["unireward_style"] = d["style"]

                agg["ur_mean"].append(safe_mean(d["mean"]))
                agg["ur_best"].append(safe_max(d["mean"]))
                agg["ur_align_mean"].append(safe_mean(d["alignment"]))
                agg["ur_coh_mean"].append(safe_mean(d["coherence"]))
                agg["ur_style_mean"].append(safe_mean(d["style"])) 

                j_star = int(np.argmax(d["mean"]))
                agg["ur_align_best"].append(float(d["alignment"][j_star]))
                agg["ur_coh_best"].append(float(d["coherence"][j_star]))
                agg["ur_style_best"].append(float(d["style"][j_star]))               

            f.write(json.dumps(out, ensure_ascii=False) + "\n")

            if (i + 1) % 50 == 0:
                print(f"[{i+1}/{len(records)}] scored.")

    summary = {
        "num_prompts": len(records),
        "elapsed_sec": time.time() - t0,
        "mean@K": {
            "hpsv2.1": safe_mean(agg["hps_mean"]) if agg["hps_mean"] else None,
            "deqa": safe_mean(agg["deqa_mean"]) if agg["deqa_mean"] else None,
            "pickscore": safe_mean(agg["pick_mean"]) if agg["pick_mean"] else None,
            "imagereward": safe_mean(agg["ir_mean"]) if agg["ir_mean"] else None,
            "aesthetic": safe_mean(agg["aest_mean"]) if agg["aest_mean"] else None,
            "unireward": safe_mean(agg["ur_mean"]) if agg["ur_mean"] else None,
            "unireward": safe_mean(agg["ur_align_mean"]) if agg["ur_align_mean"] else None,
            "unireward": safe_mean(agg["ur_coh_mean"]) if agg["ur_coh_mean"] else None,
            "unireward": safe_mean(agg["ur_style_mean"]) if agg["ur_style_mean"] else None,

        },
        "best@K": {
            "hpsv2.1": safe_mean(agg["hps_best"]) if agg["hps_best"] else None,
            "deqa": safe_mean(agg["deqa_best"]) if agg["deqa_best"] else None,
            "pickscore": safe_mean(agg["pick_best"]) if agg["pick_best"] else None,
            "imagereward": safe_mean(agg["ir_best"]) if agg["ir_best"] else None,
            "aesthetic": safe_mean(agg["aest_best"]) if agg["aest_best"] else None,
            "unireward": safe_mean(agg["ur_best"]) if agg["ur_best"] else None,
            "unireward": safe_mean(agg["ur_align_best"]) if agg["ur_align_best"] else None,
            "unireward": safe_mean(agg["ur_coh_best"]) if agg["ur_coh_best"] else None,
            "unireward": safe_mean(agg["ur_style_best"]) if agg["ur_style_best"] else None,
        },
        "artifacts": {"scores_jsonl": scores_path},
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()

'''
drawbench环境下



python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt1600/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086 \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt1600/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086 \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-7B-GCPO-HPS/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086 \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-7B/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086 \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

  

STAGE模型
python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/hps_gdino_git_ours/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086 \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions


python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-1B/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-1B-GCPO-HPS/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-7B-GCPO-HPS_chongxia/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt500/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt800/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt500/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

  python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt800/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086

  python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt1000/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores \
  --enable-hps \
  --hps-ckpt checkpoints/HPSv2/HPS_v2.1_compressed.pt \
  --hps-clip-bin checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K/open_clip_pytorch_model.bin \
  --enable-pickscore \
  --pickscore-model checkpoints/PickScore_v1 \
  --pickscore-clip checkpoints/CLIP-ViT-H-14-laion2B-s32B-b79K \
  --enable-aesthetic \
  --aesthetic-clip checkpoints/clip-vit-large-patch14 \
  --aesthetic-head checkpoints/aesthetic-predictor/sa_0_4_vit_l_14_linear.pth \
  --enable-imagereward \
  --imagereward-ckpt checkpoints/ImageReward \
  --enable-deqa \
  --deqa-url http://127.0.0.1:18086  

  '''


# Unireward
'''
python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt1600/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt1600/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-7B-GCPO-HPS/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-7B/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

STAGE模型
python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/hps_gdino_git_ours/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-1B/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/Janus-Pro-1B-GCPO-HPS/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-7B-Soft-0alpha0-G16-eval_ckpt800/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

python janus/src/infer/score_drawbench.py \
  --results-jsonl janus/outputs/drawbench200/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt500/results.jsonl \
  --out-dir janus/outputs/drawbench200/scores_unireward \
  --enable-unireward \
  --unireward-url http://127.0.0.1:17140/v1/chat/completions

'''