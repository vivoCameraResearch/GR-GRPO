'''
Two Forward Passes
'''

import os
import textwrap
from collections import defaultdict
from typing import Any, Callable, Optional, Union
from PIL import Image

import numpy as np
import torch
import torch.utils.data
import torch.distributed as dist
from torch.utils.data import Sampler, DataLoader
import transformers
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

import time

from trl.data_utils import apply_chat_template, is_conversational
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url
from janus.models import MultiModalityCausalLM, VLChatProcessor
from utils.reward_hps import HPSv2
from utils.reward_git import GIT
from utils.reward_dinov2 import Dinov2
from utils.reward_pickscore import PickScore
from utils.reward_geneval import Geneval

import math
import torch.nn.functional as F

from dataset import MultiGenevalPromptDataset


if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb


def dbg(tag, accelerator, x):
    y = accelerator.gather_for_metrics(x)
    return y


RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class WeightedSingleFileBatchSampler(Sampler):
    """
    每次 yield 一个 list[int]（长度=per_device_batch_size），用于 DataLoader(batch_sampler=...)。
    DDP 下：同一个 step 所有 rank 选同一个文件；每个 rank 从该文件取不同 indices。
    """
    def __init__(
        self,
        dataset: MultiGenevalPromptDataset,
        weights,
        per_device_batch_size: int,
        world_size: int,
        rank: int,
        num_batches: int,
        seed: int = 42,
        replace: bool = True,
    ):
        self.dataset = dataset
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / w.sum()
        self.bs = per_device_batch_size
        self.world_size = world_size
        self.rank = rank
        self.num_batches = num_batches
        self.seed = int(seed)
        self.replace = replace

        assert len(self.weights) == len(self.dataset.file_lens), "weights 数量必须等于文件数量"

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        for step in range(self.num_batches):
            rng_choice = np.random.default_rng(self.seed + step)
            fid = int(rng_choice.choice(len(self.dataset.file_lens), p=self.weights))

            file_len = self.dataset.file_lens[fid]
            start = self.dataset.file_starts[fid]

            rng_sample = np.random.default_rng(self.seed + 10_000 * step + self.rank)
            n_total = self.bs * self.world_size
            idx_in_file = rng_sample.choice(
                file_len, size=n_total,
                replace=(self.replace or file_len < n_total)
            )
            global_idx = start + idx_in_file
            begin = self.rank * self.bs
            end = (self.rank + 1) * self.bs
            yield global_idx[begin:end].tolist()


class JanusGRPOSoftGradingTrainer(Trainer):
    """
    Trainer for Group Relative Policy Optimization (GRPO) for image generation with soft grading.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        attn_implementation: str = "flash_attention_2",
        script_args=None,
    ):
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation
        if isinstance(model, str):
            model_id = model
            model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
            )
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated."
                )

        model.language_model.config._attn_implementation == "flash_attention_2"
        for name, param in model.named_parameters():
            if name.startswith("vision_model") or name.startswith("aligner") or name.startswith("gen"):
                param.requires_grad = False
        model.language_model.config.use_cache = False
        model.language_model.gradient_checkpointing_enable()

        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # Reference model
        if is_deepspeed_zero3_enabled() and args.beta != 0:
            self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        elif peft_config is None and args.beta != 0:
            self.ref_model = create_reference_model(model)
        else:
            self.ref_model = None

        if processing_class is None:
            processing_class: VLChatProcessor = VLChatProcessor.from_pretrained(model_id)

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str) and 'hps' in reward_func:
                reward_funcs[i] = HPSv2(args)
            elif isinstance(reward_func, str) and 'git' in reward_func:
                reward_funcs[i] = GIT(args)
            elif isinstance(reward_func, str) and 'dinov2' in reward_func:
                reward_funcs[i] = Dinov2(args)
            elif isinstance(reward_func, str) and 'pickscore' in reward_func:
                reward_funcs[i] = PickScore(args)
            elif isinstance(reward_func, str) and 'geneval' in reward_func:
                reward_funcs[i] = Geneval(args)
            else:
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        def data_collator(features):
            return features

        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.new_generations_image_str = args.new_generations_image

        self.beta = args.beta
        self.beta_true = args.beta_true

        model.warnings_issued["estimate_tokens"] = True
        self._metrics = defaultdict(list)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        self.model_accepts_loss_kwargs = False

        if self.beta != 0:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)
        else:
            self.ref_model = None

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)
            elif isinstance(reward_func, Dinov2) or isinstance(reward_func, PickScore) or isinstance(reward_func, HPSv2) or isinstance(reward_func, GIT):
                reward_func.load_to_device(self.accelerator.device)

        self.user_end_token_id = self.processing_class.tokenizer.encode('\n')[1]
        self.image_start_token_id = self.processing_class.tokenizer.encode(self.processing_class.image_start_tag)[1]
        self.image_token_num_per_image = args.image_token_num_per_image
        self.cfg_weight = args.cfg_weight
        self.image_gen_temperature = 1
        self.img_size = args.img_size
        self.patch_size = args.patch_size
        self.max_textcot_length = args.max_textcot_length
        self._train_start_time = time.time()

        # Multi loss config
        self.multi_enable = args.multi_enable
        self.multi_alpha = args.multi_alpha
        self.multi_alpha_s = args.multi_alpha_s
        self.multi_alpha0 = args.multi_alpha0
        self.multi_pos_threshold = args.multi_pos_threshold
        self.multi_margin0 = args.multi_margin0
        self.multi_margin_scale = args.multi_margin_scale
        self.multi_knn_cache_path = args.multi_knn_cache_path

        self._multi_nbr_idx = None   # [V, K] int64 on device
        self._multi_nbr_w = None     # [V, K] float16/float32 on device


    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    def _get_per_token_logps(self, model, input_embeds, text_ids, img_ids, attention_mask):
        def _get_per_token_logps_part(logits, input_ids):
            logits = logits[:, :-1, :]
            input_ids = input_ids[:, 1:]
            per_token_logps = []
            for logits_row, input_ids_row in zip(logits, input_ids):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)

        if img_ids is not None:
            hidden_states = model.language_model(inputs_embeds=input_embeds, attention_mask=attention_mask, output_hidden_states=True).hidden_states
            last_hidden_states = hidden_states[-1]
            image_logits = model.gen_head(last_hidden_states[:, -(img_ids.size(1)+1):, :])
            img_input_ids = torch.cat([img_ids.new_zeros(img_ids.size(0), 1), img_ids], dim=1)
            per_token_logps_img = _get_per_token_logps_part(image_logits, img_input_ids)
            return torch.cat([
                per_token_logps_img.new_zeros(
                    (per_token_logps_img.size(0), input_embeds.size(1) - per_token_logps_img.size(1) - 1)
                ),
                per_token_logps_img
            ], dim=1)
        else:
            hidden_states = model.language_model(inputs_embeds=input_embeds, attention_mask=attention_mask, output_hidden_states=True).hidden_states
            last_hidden_states = hidden_states[-1]
            text_logits = model.language_model.lm_head(last_hidden_states)
            per_token_logps_text = _get_per_token_logps_part(text_logits, text_ids)
            return per_token_logps_text


    def _prepare_inputs(self, inputs: dict[str, Union[torch.Tensor, Any]]) -> dict[str, Union[torch.Tensor, Any]]:
        return inputs

    def top_k_top_p_filtering(
        self,
        logits,
        top_k: int = 0,
        top_p: float = 1.0,
        filter_value: float = -float("Inf"),
        min_tokens_to_keep: int = 1,
    ):
        """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering."""
        if top_k > 0:
            top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = filter_value

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            if min_tokens_to_keep > 1:
                sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = filter_value
        return logits

    def _load_multi_knn_tables(self, base_model: PreTrainedModel, device: torch.device):
        if (not self.multi_enable) or (self._multi_nbr_idx is not None):
            return

        if self.multi_knn_cache_path is not None and os.path.exists(self.multi_knn_cache_path):
            try:
                ckpt = torch.load(self.multi_knn_cache_path, map_location="cpu", weights_only=True)
                self._multi_nbr_idx = ckpt["nbr_idx"].to(device=device, dtype=torch.long)
                self._multi_nbr_w = ckpt["nbr_w"].to(device=device, dtype=torch.float16)
                self.accelerator.wait_for_everyone()
                return
            except Exception as e:
                if self.accelerator.is_main_process:
                    print(f"Warning: Failed to load KNN cache: {e}")

        raise RuntimeError("Run janus/src/gcpo/src/open_r1/build_knn_table.py at first, and set multi_knn_cache_path.")


    def _get_img_pred_logits(self, model_mm: PreTrainedModel, input_embeds, img_ids, attention_mask, b_group):
        """Return logits_pred for image token prediction: [B, T, V]"""
        hidden_states = model_mm.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True
        ).hidden_states
        last_hidden = hidden_states[-1]
        image_logits = model_mm.gen_head(last_hidden[:, -(img_ids.size(1) + 1):, :])
        logits_pred = image_logits[:, :-1, :]
        return logits_pred


    def log_more_metrics(self, expanded_meta_datas, total_generated_tokens_img, rewards_per_func, loss_dict, advantages, device):
        tags = ['single_object', 'two_object', 'counting', 'colors', 'position', 'color_attr']
        num_tags = len(tags)
        tag_to_idx = {t: i for i, t in enumerate(tags)}

        local_correct = torch.zeros(num_tags, device=device, dtype=torch.long)
        local_total   = torch.zeros(num_tags, device=device, dtype=torch.long)

        local_actor_pos_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_actor_pos_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)
        local_actor_neg_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_actor_neg_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)
        local_actor_all_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_actor_all_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)

        local_pos_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_pos_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)
        local_neg_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_neg_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)

        for i in range(len(total_generated_tokens_img)):
            tag = expanded_meta_datas[i]['tag']
            idx = tag_to_idx.get(tag, None)
            if idx is None:
                continue

            r = rewards_per_func[i]
            r = r.item() if torch.is_tensor(r) else r

            local_total[idx] += 1
            if r == 1:
                local_correct[idx] += 1

            actor_logps = loss_dict['token-cot']['per_token_logps'][i]
            ref_logps = loss_dict['token-cot']['ref_per_token_logps'][i]
            T = ref_logps.numel()
            if T == 0:
                continue

            ref_nll_per_token = (-ref_logps.sum()) / T
            actor_nll_per_token = (-actor_logps.sum()) / T

            local_actor_all_nll_sum[idx] += actor_nll_per_token
            local_actor_all_cnt[idx] += 1

            if r == 1:
                local_actor_pos_nll_sum[idx] += actor_nll_per_token
                local_actor_pos_cnt[idx] += 1
                local_pos_nll_sum[idx] += ref_nll_per_token
                local_pos_cnt[idx] += 1
            else:
                local_actor_neg_nll_sum[idx] += actor_nll_per_token
                local_actor_neg_cnt[idx] += 1
                local_neg_nll_sum[idx] += ref_nll_per_token
                local_neg_cnt[idx] += 1

        g_actor_pos_sum = self.accelerator.reduce(local_actor_pos_nll_sum, reduction="sum")
        g_actor_pos_cnt = self.accelerator.reduce(local_actor_pos_cnt,     reduction="sum")
        g_actor_neg_sum = self.accelerator.reduce(local_actor_neg_nll_sum, reduction="sum")
        g_actor_neg_cnt = self.accelerator.reduce(local_actor_neg_cnt,     reduction="sum")
        g_actor_all_sum = self.accelerator.reduce(local_actor_all_nll_sum, reduction="sum")
        g_actor_all_cnt = self.accelerator.reduce(local_actor_all_cnt,     reduction="sum")
        g_correct = self.accelerator.reduce(local_correct, reduction="sum")
        g_total   = self.accelerator.reduce(local_total,   reduction="sum")
        g_pos_sum = self.accelerator.reduce(local_pos_nll_sum, reduction="sum")
        g_pos_cnt = self.accelerator.reduce(local_pos_cnt,     reduction="sum")
        g_neg_sum = self.accelerator.reduce(local_neg_nll_sum, reduction="sum")
        g_neg_cnt = self.accelerator.reduce(local_neg_cnt,     reduction="sum")

        if self.accelerator.is_main_process:
            self._metrics["All_correctNUM"].append(g_correct.sum().item())
            self._metrics["All_NUM"].append(g_total.sum().item())
            for j, tag in enumerate(tags):
                if g_total[j].item() > 0:
                    self._metrics[f"subtask_{tag}"].append((g_correct[j].float() / g_total[j].float()).item())
                    self._metrics[f"subtask_correctNUM_{tag}"].append(g_correct[j].float().item())
                    self._metrics[f"subtask_NUM_{tag}"].append(g_total[j].float().item())

                if g_actor_pos_cnt[j].item() > 0:
                    self._metrics[f"actor_nll_pos/{tag}"].append((g_actor_pos_sum[j] / g_actor_pos_cnt[j].float()).item())
                if g_actor_neg_cnt[j].item() > 0:
                    self._metrics[f"actor_nll_neg/{tag}"].append((g_actor_neg_sum[j] / g_actor_neg_cnt[j].float()).item())
                if g_actor_all_cnt[j].item() > 0:
                    self._metrics[f"actor_nll_all/{tag}"].append((g_actor_all_sum[j] / g_actor_all_cnt[j].float()).item())
                if g_actor_pos_cnt[j].item() > 0 and g_actor_neg_cnt[j].item() > 0:
                    gap = (g_actor_pos_sum[j] / g_actor_pos_cnt[j].float()) - (g_actor_neg_sum[j] / g_actor_neg_cnt[j].float())
                    self._metrics[f"actor_nll_gap/{tag}"].append(gap.item())

                if g_pos_cnt[j].item() > 0:
                    self._metrics[f"ref_nll_pos/{tag}"].append((g_pos_sum[j] / g_pos_cnt[j].float()).item())
                if g_neg_cnt[j].item() > 0:
                    self._metrics[f"ref_nll_neg/{tag}"].append((g_neg_sum[j] / g_neg_cnt[j].float()).item())
                if g_pos_cnt[j].item() > 0 and g_neg_cnt[j].item() > 0:
                    gap = (g_pos_sum[j] / g_pos_cnt[j].float()) - (g_neg_sum[j] / g_neg_cnt[j].float())
                    self._metrics[f"ref_nll_gap/{tag}"].append(gap.item())

        self._metrics["advantages"].append(self.accelerator.gather_for_metrics(advantages).mean().item())


    def get_train_dataloader(self):
        if getattr(self, "geneval_style", False):
            world_size = self.accelerator.num_processes
            rank = self.accelerator.process_index
            bs = self.args.per_device_train_batch_size
            seed = getattr(self.args, "seed", 42)

            if getattr(self.args, "max_steps", -1) and self.args.max_steps > 0:
                num_batches = int(self.args.max_steps * max(1, self.args.gradient_accumulation_steps))
            else:
                denom = bs * world_size
                num_batches = math.ceil(len(self.train_dataset) / max(1, denom))

            weights = getattr(self.args, "train_datagrade_weights", None)
            if weights is None:
                raise ValueError("需要在 args 里提供 train_datagrade_weights")
            weights = [float(x) for x in weights.split(",")]

            batch_sampler = WeightedSingleFileBatchSampler(
                dataset=self.train_dataset,
                weights=weights,
                per_device_batch_size=bs,
                world_size=world_size,
                rank=rank,
                num_batches=num_batches,
                seed=seed,
                replace=True,
            )

            dl = DataLoader(
                self.train_dataset,
                batch_sampler=batch_sampler,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
                collate_fn=self.data_collator,
                persistent_workers=(self.args.dataloader_num_workers > 0),
            )
            if self.accelerator.is_main_process:
                print('-' * 10)
                print(type(self.train_dataset), type(getattr(self, "train_dataloader", None)))
                print("[VERIFY] dl.batch_sampler =", dl.batch_sampler.__class__.__name__)
                print("[VERIFY] world_size/rank/bs =", world_size, rank, bs)
            return dl

        return super().get_train_dataloader()


    def _compute_multi_loss(
        self,
        base_model_mm: PreTrainedModel,
        input_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        img_ids: torch.Tensor,
        rewards: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        """Compute composable soft-target Multi loss."""
        device = self.accelerator.device
        N, T = img_ids.size(0), img_ids.size(1)
        n_groups = N // group_size
        if n_groups <= 0:
            return torch.zeros([], device=device, dtype=rewards.dtype)

        self._load_multi_knn_tables(base_model_mm, device=device)
        if (self._multi_nbr_idx is None) or (self._multi_nbr_w is None):
            return torch.zeros([], device=device, dtype=torch.float32)

        L_multi = torch.zeros([], device=rewards.device, dtype=rewards.dtype)
        rewards_g = rewards.view(n_groups, group_size)
        img_ids_g = img_ids.view(n_groups, group_size, T)
        effective_n_groups = 0

        for b in range(n_groups):
            r = rewards_g[b]
            pos_idx = torch.nonzero(r > self.multi_pos_threshold, as_tuple=False).squeeze(-1)
            n_pos = int(pos_idx.numel())
            is_valid_group = (n_pos > 0)

            if is_valid_group:
                best_j = int(pos_idx[0].item())
                w_pos = float(n_pos) / float(group_size)
                alpha_0 = self.multi_alpha0
                effective_n_groups += 1
            else:
                best_j = 0
                w_pos = 0.0
                alpha_0 = 0.0
                pos_idx = torch.zeros((1,), device=device, dtype=torch.long)

            best_global = b * group_size + best_j

            logits_best = self._get_img_pred_logits(
                model_mm=base_model_mm,
                input_embeds=input_embeds[best_global:best_global + 1],
                img_ids=img_ids[best_global:best_global + 1],
                attention_mask=attention_mask[best_global:best_global + 1],
                b_group=b
            )  # [1, T, V]

            ref_logits_best = None
            if self.ref_model is not None:
                self.ref_model.eval()
                with torch.no_grad():
                    ref_logits_best = self._get_img_pred_logits(
                        model_mm=self.ref_model,
                        input_embeds=input_embeds[best_global:best_global + 1],
                        img_ids=img_ids[best_global:best_global + 1],
                        attention_mask=attention_mask[best_global:best_global + 1],
                        b_group=b
                    )  # [1, T, V]

            if not is_valid_group:
                z = logits_best.sum()
                if ref_logits_best is not None:
                    z = z + ref_logits_best.sum()
                L_multi = L_multi + (0.0 * z)
                continue

            pos_global = b * group_size + pos_idx

            top2 = torch.topk(logits_best, k=2, dim=-1).values
            delta_z = top2[..., 0] - top2[..., 1]
            w_t = torch.sigmoid((self.multi_margin0 - delta_z) / max(self.multi_margin_scale, 1e-6)).squeeze(0)
            lse = torch.logsumexp(logits_best, dim=-1).squeeze(0)

            group_loss = 0.0
            for t in range(T):
                tok_pos_t = img_ids[pos_global, t]
                S_ids, counts = torch.unique(tok_pos_t, return_counts=True)
                counts = counts.to(dtype=torch.float32)

                nbr_ids = self._multi_nbr_idx[S_ids]
                nbr_w = self._multi_nbr_w[S_ids].to(dtype=torch.float32)
                cw = (counts.unsqueeze(1) * nbr_w).reshape(-1)
                nid = nbr_ids.reshape(-1)

                N_ids, inv = torch.unique(nid, return_inverse=True)
                tilde = torch.zeros((N_ids.numel(),), device=device, dtype=torch.float32)
                tilde.scatter_add_(0, inv, cw)

                U_ids = torch.unique(torch.cat([S_ids, N_ids], dim=0))
                pc = torch.zeros((U_ids.numel(),), device=device, dtype=torch.float32)

                posS = torch.searchsorted(U_ids, S_ids)
                pc[posS] += counts
                posN = torch.searchsorted(U_ids, N_ids)
                pc[posN] += float(self.multi_alpha_s) * tilde

                if alpha_0 > 0 and ref_logits_best is not None:
                    ref_logits_U = ref_logits_best[0, t, U_ids]
                    pi0 = torch.softmax(ref_logits_U, dim=-1)
                    pc += float(alpha_0) * pi0.detach()

                q = pc / (pc.sum() + 1e-12)
                logp_U = logits_best[0, t, U_ids] - lse[t]
                ce_t = -(q * logp_U).sum()
                group_loss = group_loss + (w_t[t] * ce_t)

            L_multi = L_multi + (w_pos * group_loss)

        L_multi = L_multi / (float(T) * max(1.0, float(effective_n_groups)))
        return L_multi


    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        selected_new_generations_image = {
            "acc0":     int(self.new_generations_image_str.split(',')[0]),
            "acc0_25":  int(self.new_generations_image_str.split(',')[1]),
            "acc25_50": int(self.new_generations_image_str.split(',')[2]),
            "acc50_75": int(self.new_generations_image_str.split(',')[3]),
            "acc75_100":int(self.new_generations_image_str.split(',')[4]),
            "acc100":   int(self.new_generations_image_str.split(',')[5]),
        }

        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        if self.geneval_style:
            image_gen_prompt = [x["raw_prompt"] for x in inputs]
            meta_datas = [x["meta_datas"] for x in inputs]
            self.new_generations_image = selected_new_generations_image[meta_datas[0]['dataset_source']]
            expanded_meta_datas = []
            for meta in meta_datas:
                expanded_meta_datas.extend([meta] * self.new_generations_image)
        else:
            image_gen_prompt = [x["raw_prompt"] for x in inputs]

        device = self.accelerator.device

        image_gen_prompt_list = []
        for gen_prompt in image_gen_prompt:
            conversation = [
                {"role": "User", "content": gen_prompt},
                {"role": "Assistant", "content": ""},
            ]
            sft_format = self.processing_class.apply_sft_template_for_multi_turn_prompts(
                conversations=conversation,
                sft_format=self.processing_class.sft_format,
                system_prompt="",
            )
            image_gen_prompt_list.append(sft_format)

        prompt_inputs = self.processing_class.tokenizer(
            text=image_gen_prompt_list,
            return_tensors="pt",
            padding=True,
            padding_side="right",
            add_special_tokens=True,
        )

        prompt_ids, attention_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        prompt_ids = prompt_ids.to('cuda')
        attention_mask = attention_mask.to('cuda')
        prompt_ids = torch.cat([prompt_ids, prompt_ids.new_full((prompt_ids.size(0), 1), self.image_start_token_id)], dim=1)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))], dim=1)

        prompt_ids = prompt_ids.repeat_interleave(self.new_generations_image, dim=0)
        attention_mask = attention_mask.repeat_interleave(self.new_generations_image, dim=0)

        torch.set_grad_enabled(False)
        loss_dict = {}
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            unwrapped_model.language_model.config.use_cache = False
            unwrapped_model.language_model.gradient_checkpointing_disable()

            inputs_embeds = unwrapped_model.language_model.get_input_embeddings()(prompt_ids)
            pad_input_embeds = unwrapped_model.language_model.get_input_embeddings()(prompt_ids.new_full((1, 1), self.processing_class.pad_id))
            total_generated_tokens_img = []

            cond_inputs_embeds = inputs_embeds
            cond_attention_mask = attention_mask
            uncond_inputs_embeds = cond_inputs_embeds.clone()
            uncond_inputs_embeds[:, 1:-1] = pad_input_embeds

            inputs_embeds_img = torch.repeat_interleave(cond_inputs_embeds, 2, dim=0)
            inputs_embeds_img[1::2] = uncond_inputs_embeds
            attention_mask_img = torch.repeat_interleave(cond_attention_mask, 2, dim=0)
            attention_mask_img[1::2] = torch.ones_like(attention_mask_img[1::2])

            split_size = 32
            for jj in range(0, inputs_embeds_img.shape[0], split_size):
                start = jj
                end = min(jj + split_size, inputs_embeds_img.shape[0])
                generated_tokens = torch.zeros(((end - start) // 2, self.image_token_num_per_image), dtype=torch.int64).cuda()
                cur_inputs_embeds_img = inputs_embeds_img[start:end]
                cur_attention_mask_img = attention_mask_img[start:end]

                for k in range(self.image_token_num_per_image):
                    outputs = unwrapped_model.language_model.model(
                        inputs_embeds=cur_inputs_embeds_img,
                        use_cache=True,
                        past_key_values=outputs.past_key_values if k != 0 else None,
                        attention_mask=cur_attention_mask_img
                    )

                    hidden_states = outputs.last_hidden_state
                    logits = unwrapped_model.gen_head(hidden_states[:, -1, :])
                    logit_cond = logits[0::2, :]
                    logit_uncond = logits[1::2, :]

                    logits = logit_uncond + self.cfg_weight * (logit_cond - logit_uncond)
                    probs = torch.softmax(logits / self.image_gen_temperature, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                    generated_tokens[:, k] = next_token.squeeze(dim=-1)

                    next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
                    img_embeds = unwrapped_model.prepare_gen_img_embeds(next_token)
                    cur_inputs_embeds_img = img_embeds.unsqueeze(dim=1)
                    cur_attention_mask_img = torch.cat([cur_attention_mask_img, cur_attention_mask_img.new_ones((cur_attention_mask_img.shape[0], 1), dtype=torch.int)], dim=1)

                    del logits, probs, logit_cond, logit_uncond, hidden_states, next_token

                total_generated_tokens_img.append(generated_tokens)

        total_generated_tokens_img = torch.cat(total_generated_tokens_img, dim=0)

        model.module.language_model.gradient_checkpointing_enable()
        torch.set_grad_enabled(True)
        input_embeds = torch.cat(
            [
                model.module.language_model.get_input_embeddings()(prompt_ids),
                model.module.prepare_gen_img_embeds(total_generated_tokens_img)
            ],
            dim=1
        )
        attention_mask = torch.cat(
            [attention_mask, torch.ones_like(total_generated_tokens_img)],
            dim=1
        )

        per_token_logps = self._get_per_token_logps(
            model=model.module,
            input_embeds=input_embeds,
            text_ids=None,
            img_ids=total_generated_tokens_img,
            attention_mask=attention_mask
        )
        prompt_length = prompt_ids.size(1)
        per_token_logps = per_token_logps[:, prompt_length - 1:]
        completion_mask = torch.ones_like(total_generated_tokens_img)

        if self.ref_model is not None:
            self.ref_model.eval()
            with torch.no_grad():
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model,
                    input_embeds=input_embeds,
                    text_ids=None,
                    img_ids=total_generated_tokens_img,
                    attention_mask=attention_mask,
                )
            ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1:]
        else:
            ref_per_token_logps = torch.zeros_like(per_token_logps)

        loss_dict['token-cot'] = {
            'per_token_logps': per_token_logps,
            'ref_per_token_logps': ref_per_token_logps,
            'completion_mask': completion_mask,
        }
        torch.set_grad_enabled(False)

        total_generated_tokens_img = total_generated_tokens_img.detach()

        with unwrap_model_for_generation(model.module.gen_vision_model, self.accelerator) as unwrapped_model:
            dec = unwrapped_model.decode_code(
                total_generated_tokens_img.to(dtype=torch.int),
                shape=[total_generated_tokens_img.shape[0], 8, self.img_size // self.patch_size, self.img_size // self.patch_size]
            )
            dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
            dec = np.clip((dec + 1) / 2 * 255, 0, 255)
            visual_img = np.zeros((total_generated_tokens_img.shape[0], self.img_size, self.img_size, 3), dtype=np.uint8)
            visual_img[:, :, :] = dec
            images = [Image.fromarray(visual_img[idx]) for idx in range(visual_img.shape[0])]

            current_step = self.state.global_step
            if current_step % 100 == 0:
                prompts = [input["raw_prompt"] for input in inputs for _ in range(self.new_generations_image)]
                save_dir = os.path.join(self.img_save_dir, f"step-{current_step}")
                if self.accelerator.is_main_process:
                    os.makedirs(save_dir, exist_ok=True)
                self.accelerator.wait_for_everyone()
                for index, image in enumerate(images):
                    global_rank = self.accelerator.process_index
                    safe_prompt = prompts[index].replace(" ", "_").replace("/", "_")
                    image.save(os.path.join(save_dir, f"index_{index}_gpu_{global_rank}_{safe_prompt[:50]}.png"))

        prompts = [input["raw_prompt"] for input in inputs for _ in range(self.new_generations_image)]
        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(zip(self.reward_funcs, self.reward_processing_classes)):
            if isinstance(reward_func, PreTrainedModel):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                reward_func.eval()
                with torch.no_grad():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
            else:
                reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                for key in reward_kwargs:
                    for example in inputs:
                        reward_kwargs[key].extend([example[key]] * self.new_generations_image * self.new_generations_image)
                if self.geneval_style:
                    output_reward_func = reward_func(prompts=prompts, images=images, good_image=None, num_generations=self.new_generations_image, geneval_meta_data=expanded_meta_datas, **reward_kwargs)
                else:
                    output_reward_func = reward_func(prompts=prompts, images=images, good_image=None, num_generations=self.new_generations_image, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        rewards = rewards_per_func.sum(dim=1)

        mean_grouped_rewards = rewards.view(-1, self.num_generations * self.new_generations_image).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations * self.new_generations_image).std(dim=1)
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations * self.new_generations_image, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations * self.new_generations_image, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
        self._metrics["adv std=0"].append(self.accelerator.gather_for_metrics(std_grouped_rewards == 0).sum().item())

        self.log_more_metrics(expanded_meta_datas, total_generated_tokens_img, rewards_per_func, loss_dict, advantages, device)

        torch.set_grad_enabled(True)

        per_token_logps_list, ref_per_token_logps_list, completion_mask_list = [], [], []
        for key in ['token-cot']:
            if loss_dict[key]['per_token_logps'] is None:
                loss_dict[key]['loss'] = None
                continue
            per_token_logps_list.append(loss_dict[key]['per_token_logps'])
            ref_per_token_logps_list.append(loss_dict[key]['ref_per_token_logps'])
            completion_mask_list.append(loss_dict[key]['completion_mask'])
        per_token_logps = torch.cat(per_token_logps_list, dim=1)
        ref_per_token_logps = torch.cat(ref_per_token_logps_list, dim=1)
        completion_mask = torch.cat(completion_mask_list, dim=1)

        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)

        log_ratio = per_token_logps - ref_per_token_logps
        coef_1 = torch.clamp(log_ratio, -0.5, 0.5)
        coef_1 = torch.exp(coef_1)
        coef_1 = coef_1.cumsum(dim=-1) / torch.arange(1, coef_1.size(1) + 1, dtype=coef_1.dtype, device=coef_1.device)

        per_token_loss = per_token_loss * coef_1
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        per_token_loss = -(per_token_loss - self.beta * self.beta_true * per_token_kl)
        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()

        if self.multi_enable and (self.multi_alpha > 0):
            group_size = int(self.num_generations * self.new_generations_image)
            base_model_mm = model.module if hasattr(model, "module") else model
            L_multi = self._compute_multi_loss(
                base_model_mm=base_model_mm,
                input_embeds=input_embeds,
                attention_mask=attention_mask,
                img_ids=total_generated_tokens_img,
                rewards=rewards,
                group_size=group_size,
            )
            loss = loss + (self.multi_alpha * L_multi)

        mean_kl = ((per_token_kl * completion_mask).sum() / completion_mask.sum()).detach()

        g_Lm = dbg("gather L_multi", self.accelerator, L_multi.detach())
        g_kl = dbg("gather mean_kl", self.accelerator, mean_kl)
        g_ls = dbg("gather loss", self.accelerator, loss.detach())
        g_rw = dbg("gather rewards", self.accelerator, rewards.detach() if torch.is_tensor(rewards) else rewards)

        if self.accelerator.is_main_process:
            self._metrics["loss_multi"].append(g_Lm.mean().item())
            self._metrics["kl"].append(g_kl.mean().item())
            self._metrics["loss"].append(g_ls.mean().item())
            self._metrics["reward"].append(g_rw.mean().item())

        reward_per_func = self.accelerator.gather_for_metrics(rewards_per_func).mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        self._metrics["reward_std"].append(self.accelerator.gather_for_metrics(std_grouped_rewards).mean().item())
        self._metrics["advantages"].append(self.accelerator.gather_for_metrics(advantages).mean().item())

        return loss


    @torch.no_grad()
    def evaluate_images(
        self,
        eval_dataloader,
        metric_key_prefix: str = "eval",
        save_images: bool = True,
        save_every_steps: int = 200,
        max_save_images: int = 8,
    ):
        """Generate images, compute rewards, aggregate metrics and log."""
        device = self.accelerator.device
        self.model.eval()

        total_reward_sum = 0.0
        total_reward_cnt = 0
        num_funcs = len(self.reward_funcs)
        per_func_sum = torch.zeros(num_funcs, dtype=torch.float64, device="cpu")
        per_func_cnt = 0
        reward_std_sum = 0.0
        reward_std_cnt = 0

        for batch in eval_dataloader:
            inputs = batch

            geneval_style = getattr(self, "geneval_style", False)
            if geneval_style:
                image_gen_prompt = [x["raw_prompt"] for x in inputs]
                meta_datas = [x["meta_datas"] for x in inputs]
                expanded_meta_datas = []
                for meta in meta_datas:
                    expanded_meta_datas.extend([meta] * self.new_generations_image)
            else:
                image_gen_prompt = [x["raw_prompt"] for x in inputs]
                expanded_meta_datas = None

            image_gen_prompt_list = []
            for gen_prompt in image_gen_prompt:
                conversation = [
                    {"role": "User", "content": gen_prompt},
                    {"role": "Assistant", "content": ""},
                ]
                sft_format = self.processing_class.apply_sft_template_for_multi_turn_prompts(
                    conversations=conversation,
                    sft_format=self.processing_class.sft_format,
                    system_prompt="",
                )
                image_gen_prompt_list.append(sft_format)

            prompt_inputs = self.processing_class.tokenizer(
                text=image_gen_prompt_list,
                return_tensors="pt",
                padding=True,
                padding_side="right",
                add_special_tokens=True,
            )
            prompt_ids = prompt_inputs["input_ids"].to(device)
            attention_mask = prompt_inputs["attention_mask"].to(device)

            prompt_ids = torch.cat(
                [prompt_ids, prompt_ids.new_full((prompt_ids.size(0), 1), self.image_start_token_id)],
                dim=1,
            )
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))],
                dim=1,
            )

            prompt_ids = prompt_ids.repeat_interleave(self.new_generations_image, dim=0)
            attention_mask = attention_mask.repeat_interleave(self.new_generations_image, dim=0)

            with torch.inference_mode():
                with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                    unwrapped_model.language_model.config.use_cache = True
                    unwrapped_model.language_model.gradient_checkpointing_disable()

                    inputs_embeds = unwrapped_model.language_model.get_input_embeddings()(prompt_ids)
                    pad_input_embeds = unwrapped_model.language_model.get_input_embeddings()(
                        prompt_ids.new_full((1, 1), self.processing_class.pad_id)
                    )

                    cond_inputs_embeds = inputs_embeds
                    cond_attention_mask = attention_mask
                    uncond_inputs_embeds = cond_inputs_embeds.clone()
                    uncond_inputs_embeds[:, 1:-1] = pad_input_embeds

                    inputs_embeds_img = torch.repeat_interleave(cond_inputs_embeds, 2, dim=0)
                    inputs_embeds_img[1::2] = uncond_inputs_embeds
                    attention_mask_img = torch.repeat_interleave(cond_attention_mask, 2, dim=0)
                    attention_mask_img[1::2] = torch.ones_like(attention_mask_img[1::2])

                    split_size = 32
                    token_chunks = []
                    for jj in range(0, inputs_embeds_img.shape[0], split_size):
                        start = jj
                        end = min(jj + split_size, inputs_embeds_img.shape[0])

                        generated_tokens = torch.zeros(
                            ((end - start) // 2, self.image_token_num_per_image),
                            dtype=torch.int64, device=device,
                        )
                        cur_inputs_embeds_img = inputs_embeds_img[start:end]
                        cur_attention_mask_img = attention_mask_img[start:end]

                        outputs = None
                        for k in range(self.image_token_num_per_image):
                            outputs = unwrapped_model.language_model.model(
                                inputs_embeds=cur_inputs_embeds_img,
                                use_cache=True,
                                past_key_values=outputs.past_key_values if (outputs is not None) else None,
                                attention_mask=cur_attention_mask_img,
                            )
                            hidden_states = outputs.last_hidden_state
                            logits = unwrapped_model.gen_head(hidden_states[:, -1, :])
                            logit_cond = logits[0::2, :]
                            logit_uncond = logits[1::2, :]
                            logits = logit_uncond + self.cfg_weight * (logit_cond - logit_uncond)
                            probs = torch.softmax(logits / self.image_gen_temperature, dim=-1)
                            next_token = torch.multinomial(probs, num_samples=1)
                            generated_tokens[:, k] = next_token.squeeze(1)

                            next_token2 = torch.cat([next_token.unsqueeze(1), next_token.unsqueeze(1)], dim=1).view(-1)
                            img_embeds = unwrapped_model.prepare_gen_img_embeds(next_token2)
                            cur_inputs_embeds_img = img_embeds.unsqueeze(1)
                            cur_attention_mask_img = torch.cat(
                                [cur_attention_mask_img, cur_attention_mask_img.new_ones((cur_attention_mask_img.size(0), 1))],
                                dim=1,
                            )

                        token_chunks.append(generated_tokens)

                    total_generated_tokens_img = torch.cat(token_chunks, dim=0)

            base_model = self.model.module if hasattr(self.model, "module") else self.model
            with torch.inference_mode():
                with unwrap_model_for_generation(base_model.gen_vision_model, self.accelerator) as unwrapped_vision:
                    dec = unwrapped_vision.decode_code(
                        total_generated_tokens_img.to(dtype=torch.int),
                        shape=[
                            total_generated_tokens_img.shape[0], 8,
                            self.img_size // self.patch_size,
                            self.img_size // self.patch_size,
                        ],
                    )
                    dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
                    dec = np.clip((dec + 1) / 2 * 255, 0, 255).astype(np.uint8)
                    images = [Image.fromarray(dec[i]) for i in range(dec.shape[0])]

            if save_images and getattr(self, "img_save_dir", None) and (self.state.global_step % save_every_steps == 0):
                if self.accelerator.is_main_process:
                    save_dir = os.path.join(self.img_save_dir, f"{metric_key_prefix}-step-{self.state.global_step}")
                    os.makedirs(save_dir, exist_ok=True)
                    prompts_rep = [x["raw_prompt"] for x in inputs for _ in range(self.new_generations_image)]
                    for idx in range(min(max_save_images, len(images))):
                        safe_prompt = prompts_rep[idx].replace(" ", "_").replace("/", "_")
                        images[idx].save(os.path.join(save_dir, f"idx_{idx}_{safe_prompt[:50]}.png"))
                self.accelerator.wait_for_everyone()

            prompts_rep = [x["raw_prompt"] for x in inputs for _ in range(self.new_generations_image)]
            rewards_per_func = torch.zeros(len(prompts_rep), len(self.reward_funcs), device=device)

            for i, (reward_func, reward_processing_class) in enumerate(zip(self.reward_funcs, self.reward_processing_classes)):
                if isinstance(reward_func, PreTrainedModel):
                    raise NotImplementedError("This eval path expects custom image-based reward funcs, not text RM models.")
                else:
                    reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                    for key in reward_kwargs:
                        for example in inputs:
                            reward_kwargs[key].extend([example[key]] * self.new_generations_image)

                    if geneval_style:
                        out = reward_func(
                            prompts=prompts_rep, images=images, good_image=None,
                            num_generations=self.new_generations_image,
                            geneval_meta_data=expanded_meta_datas, **reward_kwargs,
                        )
                    else:
                        out = reward_func(
                            prompts=prompts_rep, images=images, good_image=None,
                            num_generations=self.new_generations_image, **reward_kwargs,
                        )
                    rewards_per_func[:, i] = torch.as_tensor(out, dtype=torch.float32, device=device)

            rewards = rewards_per_func.sum(dim=1)

            gathered_rewards = self.accelerator.gather_for_metrics(rewards)
            gathered_rewards_per_func = self.accelerator.gather_for_metrics(rewards_per_func)

            total_reward_sum += gathered_rewards.double().sum().item()
            total_reward_cnt += gathered_rewards.numel()
            per_func_sum += gathered_rewards_per_func.double().sum(dim=0).cpu()
            per_func_cnt += gathered_rewards_per_func.size(0)

            group_size = int(getattr(self, "num_generations", 1) * self.new_generations_image)
            if group_size <= 0:
                group_size = self.new_generations_image
            if gathered_rewards.numel() % group_size != 0:
                group_size = self.new_generations_image

            if group_size > 0 and (gathered_rewards.numel() % group_size == 0):
                std_grouped = gathered_rewards.view(-1, group_size).std(dim=1)
                reward_std_sum += std_grouped.double().sum().item()
                reward_std_cnt += std_grouped.numel()

            del total_generated_tokens_img, prompt_ids, attention_mask, rewards_per_func, rewards

        metrics = {}
        if total_reward_cnt > 0:
            metrics[f"{metric_key_prefix}_reward"] = total_reward_sum / total_reward_cnt
        if per_func_cnt > 0:
            for i, rf in enumerate(self.reward_funcs):
                name = rf.__class__.__name__ if not isinstance(rf, PreTrainedModel) else rf.config._name_or_path.split("/")[-1]
                metrics[f"{metric_key_prefix}_rewards/{name}"] = per_func_sum[i].item() / per_func_cnt
        if reward_std_cnt > 0:
            metrics[f"{metric_key_prefix}_reward_std"] = reward_std_sum / reward_std_cnt

        if self.accelerator.is_main_process:
            Trainer.log(self, metrics)

        return metrics


    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "eval",
    ):
        """Override HF Trainer.evaluate to use image-based eval."""
        self.in_eval = True
        self.model.eval()
        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        metrics = self.evaluate_images(eval_dataloader, metric_key_prefix=metric_key_prefix)
        self.in_eval = False
        return metrics


    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}

        if hasattr(self, "_train_start_time"):
            elapsed_sec = time.time() - self._train_start_time
            logs["time/elapsed_hour"] = elapsed_sec / 3600.0

        if hasattr(self, "state") and self.state is not None:
            logs["train/global_step"] = float(self.state.global_step)

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics.clear()


    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]
        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
