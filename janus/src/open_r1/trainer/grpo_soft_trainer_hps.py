# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
from torch.utils.data import Sampler, DataLoader
import torch.distributed as dist
import transformers
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (

    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,

    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

import time

from trl.data_utils import apply_chat_template, is_conversational, maybe_apply_chat_template
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url
from janus.models import MultiModalityCausalLM, VLChatProcessor
from utils.reward_hps import HPSv2
from utils.reward_git import GIT
# from utils.reward_gdino import GDino
from utils.reward_dinov2 import Dinov2
from utils.reward_pickscore import PickScore
from utils.reward_geneval import Geneval
# from utils.reward_orm import ORM
import shutil

import copy
import re

import math
import torch.nn.functional as F
import tempfile

from dataset import MultiHPSPromptDataset

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb


def dbg(tag, accelerator, x):
    r = accelerator.process_index
    # print(f"[{time.strftime('%H:%M:%S')}] rank={r} pid={os.getpid()} ENTER {tag} "
    #       f"shape={tuple(x.shape) if torch.is_tensor(x) else type(x)} device={getattr(x,'device',None)}",
    #       flush=True)
    y = accelerator.gather_for_metrics(x)
    # print(f"[{time.strftime('%H:%M:%S')}] rank={r} pid={os.getpid()} EXIT  {tag} "
    #       f"out_shape={tuple(y.shape) if torch.is_tensor(y) else type(y)}",
    #       flush=True)
    return y

def select_global_best_and_broadcast(rewards, input_embeds, attention_mask, img_ids, group=None):
    """
    rewards: [N]  (each rank same N)
    input_embeds: [N, L, H] (or [N, ...])
    attention_mask: [N, L]
    img_ids: [N, T]
    return: sel_input_embeds [1,...], sel_attention_mask [1,...], sel_img_ids [1,...], owner_rank, best_local_idx
    """
    if group is None:
        group = dist.group.WORLD

    rank = dist.get_rank(group)
    world = dist.get_world_size(group)

    # gather rewards to rank0
    r = rewards.detach().float()
    r_list = [torch.empty_like(r) for _ in range(world)]
    dist.all_gather(r_list, r, group=group)
    r_all = torch.cat(r_list, dim=0)  # [world*N]

    # rank0 finds global best index and broadcasts (owner_rank, best_local)
    if rank == 0:
        best_global = int(torch.argmax(r_all).item())
        N = r.numel()
        owner = best_global // N
        best_local = best_global % N
        meta = torch.tensor([owner, best_local], device=r.device, dtype=torch.int64)
    else:
        meta = torch.empty((2,), device=r.device, dtype=torch.int64)

    dist.broadcast(meta, src=0, group=group)
    owner = int(meta[0].item())
    best_local = int(meta[1].item())

    # allocate buffers for broadcasting the selected sample
    # IMPORTANT: dtype/device/shape must match exactly
    sel_input = torch.empty_like(input_embeds[:1])
    sel_mask  = torch.empty_like(attention_mask[:1])
    sel_img   = torch.empty_like(img_ids[:1])

    if rank == owner:
        sel_input.copy_(input_embeds[best_local:best_local+1])
        sel_mask.copy_(attention_mask[best_local:best_local+1])
        sel_img.copy_(img_ids[best_local:best_local+1])

    dist.broadcast(sel_input, src=owner, group=group)
    dist.broadcast(sel_mask,  src=owner, group=group)
    dist.broadcast(sel_img,   src=owner, group=group)

    return sel_input, sel_mask, sel_img, owner, best_local

# What we call a reward function is a callable that takes a list of prompts and completions and returns a list of
# rewards. When it's a string, it's a model ID, so it's loaded as a pretrained model.
RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class WeightedSingleFileBatchSampler(Sampler):
    """
    每次 yield 一个 list[int]（长度=per_device_batch_size），用于 DataLoader(batch_sampler=...)。
    DDP 下：同一个 step 所有 rank 选同一个文件（同一难度级别）；每个 rank 从该文件取不同 indices。
    """
    def __init__(
        self,
        dataset: MultiHPSPromptDataset,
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


class AvgStepTimeCallback(TrainerCallback):
    """
    每个 optimizer step 结束都向 logger 写一次：
      - time/step_sec: 本 step 用时
      - time/avg_step_sec: 截止当前的平均 step 用时
      - time/eta_sec: (可选) 估计剩余时间（仅在 max_steps>0 时）
    """
    def __init__(self, trainer, every: int = 1):
        self.trainer = trainer
        self.every = every

        self._t_train_start = None
        self._t_step_start = None
        self._total_step_time = 0.0
        self._step_cnt = 0

    def on_train_begin(self, args, state, control, **kwargs):
        self._t_train_start = time.perf_counter()
        self._t_step_start = None
        self._total_step_time = 0.0
        self._step_cnt = 0

    def on_step_begin(self, args, state, control, **kwargs):
        # 注意：这里的 step 指 optimizer step（global_step），不是 grad_accum 的 substep
        self._t_step_start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        if self._t_step_start is None:
            return

        dt = time.perf_counter() - self._t_step_start
        self._total_step_time += dt
        self._step_cnt += 1

        if (self._step_cnt % self.every) != 0:
            return

        avg = self._total_step_time / max(1, self._step_cnt)

        # ETA：只有设置了 max_steps 才有意义；否则不要乱估
        eta = None
        max_steps = getattr(args, "max_steps", -1)
        if isinstance(max_steps, int) and max_steps > 0:
            remain = max_steps - int(getattr(state, "global_step", self._step_cnt))
            remain = max(0, remain)
            eta = remain * avg

        # 只在主进程 log，避免多卡重复写
        if getattr(self.trainer, "accelerator", None) is not None:
            is_main = self.trainer.accelerator.is_main_process
        else:
            is_main = self.trainer.is_world_process_zero

        if is_main:
            payload = {
                "time/step_sec": float(dt),
                "time/avg_step_sec": float(avg),
            }
            if eta is not None:
                payload["time/eta_sec"] = float(eta)

            # 关键点：直接调用基类 Trainer.log -> 会进入 HF 的 callback 流程 -> swanlab 能收到
            Trainer.log(self.trainer, payload)
class JanusGRPOSoftTrainerHPS(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs="weqweasdas/RM-Gemma-2B",
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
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
        script_args = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        # Models
        # Trained model
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation
        if isinstance(model, str):
            model_id = model
            # torch_dtype = model_init_kwargs.get("torch_dtype")
            # if isinstance(torch_dtype, torch.dtype) or torch_dtype == "auto" or torch_dtype is None:
            #     pass  # torch_dtype is already a torch.dtype or "auto" or None
            # elif isinstance(torch_dtype, str):  # it's a str, but not "auto"
            #     torch_dtype = getattr(torch, torch_dtype)
            #     model_init_kwargs["torch_dtype"] = torch_dtype
            # else:
            #     raise ValueError(
            #         "Invalid `torch_dtype` passed to `GRPOConfig`. Expected either 'auto' or a string representing "
            #         f"a `torch.dtype` (e.g., 'float32'), but got {torch_dtype}."
            #     )
            # # Disable caching if gradient checkpointing is enabled (not supported)
            # model_init_kwargs["use_cache"] = (
            #     False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            # )
            model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True, torch_dtype=torch.bfloat16
            )
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )
        model.language_model.config._attn_implementation == "flash_attention_2"
        # freeze all vision encoders
        for name, param in model.named_parameters():
            if name.startswith("vision_model") or name.startswith("aligner") or name.startswith("gen"): # choose whatever you like here
                param.requires_grad = False
        # try gradient checkpointing
        model.language_model.config.use_cache = False
        model.language_model.gradient_checkpointing_enable()
        # remove unnecessary parameters
        # del model.vision_model
        # del model.aligner
            
        if peft_config is not None:
            model = get_peft_model(model, peft_config)

        # Reference model
        if is_deepspeed_zero3_enabled() and args.beta != 0:
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                model_id, trust_remote_code=True
            )
        elif peft_config is None and args.beta != 0:
            # If PEFT configuration is not provided, create a reference model based on the initial model.
            self.ref_model = create_reference_model(model)
        else:
            # If PEFT is used, the reference model is not needed since the adapter can be disabled
            # to revert to the initial model.
            self.ref_model = None

        # Processing class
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
            # elif isinstance(reward_func, str) and 'gdino' in reward_func:
            #     reward_funcs[i] = GDino(args)
            # elif isinstance(reward_func, str) and 'orm' in reward_func:
            #     reward_funcs[i] = ORM(args)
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

        # Reward processing class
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
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        # new_generations_image 支持两种模式：
        #   1) int / 纯数字字符串: 全局固定 G
        #   2) 逗号分隔字符串: grading 模式下每个难度级别不同的 G
        self.new_generations_image_str = str(args.new_generations_image)
        if ',' in self.new_generations_image_str:
            # grading 模式，先取第一个作为占位默认值，compute_loss 时按难度级别覆盖
            self.new_generations_image = int(self.new_generations_image_str.split(',')[0])
        else:
            self.new_generations_image = int(self.new_generations_image_str)
        # self.generation_config = GenerationConfig(
        #     max_new_tokens=self.max_completion_length,
        #     do_sample=True,  
        #     temperature=1, # HACK
        #     num_return_sequences=self.num_generations,
        #     pad_token_id=pad_token_id,
        # )

        # beta 控制是否使用ref_model. =0则不使用；ref_model用于计算KL散度、负对数似然(NLL，画图中使用)
        # beta_true 控制是否把KL loss加进去
        # 建议使用 beta=0.01(不等于0即可)， beta_true=0来控制KL loss是否加进去
        self.beta = args.beta
        self.beta_true = args.beta_true 


        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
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
        # self.add_callback(AvgStepTimeCallback(self, every=1))

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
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
            # elif isinstance(reward_func, Dinov2) or isinstance(reward_func, HPSv2) or isinstance(reward_func, GDino) or isinstance(reward_func, GIT):
            elif isinstance(reward_func, Dinov2) or isinstance(reward_func, PickScore) or isinstance(reward_func, HPSv2) or isinstance(reward_func, GIT):
                reward_func.load_to_device(self.accelerator.device)
            # elif isinstance(reward_func, ORM):
            #     reward_func.load_to_device(self.accelerator.device)
            #     reward_func.accelerator = self.accelerator
            #     if self.is_deepspeed_enabled:   
            #         reward_func.model = prepare_deepspeed(reward_func.model, self.accelerator)
            #     else:
            #         reward_func.model = self.accelerator.prepare_model(reward_func.model, evaluation_mode=True)
        
        # record image start token id
        self.user_end_token_id = self.processing_class.tokenizer.encode('\n')[1]
        # image start token for generation
        self.image_start_token_id = self.processing_class.tokenizer.encode(self.processing_class.image_start_tag)[1]
        # 576
        self.image_token_num_per_image = args.image_token_num_per_image
        self.cfg_weight = args.cfg_weight
        self.image_gen_temperature = 1
        self.img_size = args.img_size
        self.patch_size = args.patch_size
        self.max_textcot_length = args.max_textcot_length
        self._train_start_time = time.time()

        # image loss is moved to grpo_trainer_two_forward_imageloss
        # assert not self.image_loss

        # =======================
        # Multi loss (NEW) config
        # =======================
        self.multi_enable = args.multi_enable
        self.multi_alpha = args.multi_alpha    # L_multi overall weight
        self.multi_alpha_s = args.multi_alpha_s   # neighbor smoothing strength α_s
        self.multi_alpha0 = args.multi_alpha0
        self.multi_pos_threshold = args.multi_pos_threshold  # for 0/1 reward: >0.5 is pos

        # w_t from logits margin: w_t = sigmoid((m0 - Δz_t)/s)
        self.multi_margin0 = args.multi_margin0
        self.multi_margin_scale = args.multi_margin_scale

        # KNN params
        self.multi_knn_cache_path = args.multi_knn_cache_path

        # tables will be built lazily on first compute_loss
        self._multi_nbr_idx = None   # [V, K] int64 on device
        self._multi_nbr_w = None     # [V, K] float16/float32 on device

        # grading: difficulty-split 采样权重
        self.train_datagrade_weights = getattr(args, "train_datagrade_weights", None)
        


    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]


    def get_train_dataloader(self):
        # grading: 按难度分级采样不同的 G
        if getattr(self, "hps_grading_style", False):
            world_size = self.accelerator.num_processes
            rank = self.accelerator.process_index
            bs = self.args.per_device_train_batch_size
            seed = getattr(self.args, "seed", 42)

            if getattr(self.args, "max_steps", -1) and self.args.max_steps > 0:
                num_batches = int(self.args.max_steps * max(1, self.args.gradient_accumulation_steps))
            else:
                denom = bs * world_size
                num_batches = math.ceil(len(self.train_dataset) / max(1, denom))

            weights = self.train_datagrade_weights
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
                print("[VERIFY] dl.batch_sampler =", dl.batch_sampler.__class__.__name__)
                print("[VERIFY] world_size/rank/bs =", world_size, rank, bs)
            return dl

        return super().get_train_dataloader()


    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_embeds, text_ids, img_ids, attention_mask):
        def _get_per_token_logps_part(logits, input_ids):
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
            input_ids = input_ids[:, 1:]  # (B, L-1), exclude the first input ID since we don't have logits for it
            # Compute the log probabilities for the input tokens. Use a loop to reduce memory peak.
            per_token_logps = []

            for logits_row, input_ids_row in zip(logits, input_ids):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)
        # here, we only compute either text or image loss, so ids of other one could be omitted
        if img_ids is not None:
            # compute logits for image tokens
            hidden_states = model.language_model(inputs_embeds=input_embeds, attention_mask=attention_mask, output_hidden_states=True).hidden_states  # (B, L, V)
            last_hidden_states = hidden_states[-1]
            # (text input id, image start token, image input id)
            # text_ids: text input id + image start token
            # img_ids: img_id (image token)
            image_logits = model.gen_head(last_hidden_states[:, -(img_ids.size(1)+1):, :]) # image prediction
            
            img_input_ids = torch.cat([img_ids.new_zeros(img_ids.size(0), 1), img_ids], dim=1) # cat a random one here, since it is not used in the loss calculation
            per_token_logps_img = _get_per_token_logps_part(image_logits, img_input_ids) # only calculate image loss
            return torch.cat([
                per_token_logps_img.new_zeros(
                    (per_token_logps_img.size(0), input_embeds.size(1) - per_token_logps_img.size(1) - 1)
                ), # the return length should be the input length minus 1 (the last token does not need predict)
                per_token_logps_img
            ], 
            dim=1)
        else: # only calculate text ids
            hidden_states = model.language_model(inputs_embeds=input_embeds, attention_mask=attention_mask, output_hidden_states=True).hidden_states  # (B, L, V)
            last_hidden_states = hidden_states[-1]
            text_logits = model.language_model.lm_head(last_hidden_states) 
            per_token_logps_text = _get_per_token_logps_part(text_logits, text_ids) 
            return per_token_logps_text


    # Trainer "prepares" the inputs before calling `compute_loss`. It converts to tensor and move to device.
    # Since we preprocess the data in `compute_loss`, we need to override this method to skip this step.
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
        """Filter a distribution of logits using top-k and/or nucleus (top-p) filtering
        Args:
            logits: logits distribution shape (batch size, vocabulary size)
            if top_k > 0: keep only top k tokens with highest probability (top-k filtering).
            if top_p < 1.0: keep the top tokens with cumulative probability >= top_p (nucleus filtering).
                Nucleus filtering is described in Holtzman et al. (http://arxiv.org/abs/1904.09751)
            Make sure we keep at least min_tokens_to_keep per batch example in the output
        From: https://gist.github.com/thomwolf/1a5a29f6962089e871b94cbd09daf317
        """
        if top_k > 0:
            top_k = min(max(top_k, min_tokens_to_keep), logits.size(-1))  # Safety check
            # Remove all tokens with a probability less than the last token of the top-k
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            # logits = torch.ones_like(logits).to(logits.device)
            logits[indices_to_remove] = filter_value

        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above the threshold (token with 0 are kept)
            sorted_indices_to_remove = cumulative_probs > top_p
            if min_tokens_to_keep > 1:
                # Keep at least min_tokens_to_keep (set to min_tokens_to_keep-1 because we add the first one below)
                sorted_indices_to_remove[..., :min_tokens_to_keep] = 0
            # Shift the indices to the right to keep also the first token above the threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            # scatter sorted tensors to original indexing
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = filter_value
        return logits

    # # 获取“用于相似性”的 token embedding（优先 codebook，找不到就退化到 gen_head.weight）
    # def _get_token_embeds_for_knn(self, base_model: PreTrainedModel) -> torch.Tensor:
    #     """
    #     Return embeddings E of shape [V, D] for image tokens, used to build KNN graph.
    #     Prefer VQ/codebook embeddings if accessible; fallback to gen_head.weight.
    #     """
    #     # ---- try common codebook/quantizer paths (may vary by Janus version) ----
    #     cand_paths = [
    #         ("gen_vision_model", "quantize", "embedding", "weight"),
    #         ("gen_vision_model", "quantize", "embed", "weight"),
    #         ("gen_vision_model", "quantizer", "codebook", "weight"),
    #         ("gen_vision_model", "codebook", "weight"),
    #     ]
    #     for p in cand_paths:
    #         obj = base_model
    #         ok = True
    #         for name in p:
    #             if not hasattr(obj, name):
    #                 ok = False
    #                 break
    #             obj = getattr(obj, name)
    #         if ok and isinstance(obj, torch.Tensor):
    #             return obj

    #     # ---- fallback: use output projection weights as proxy token embeddings ----
    #     # gen_head usually: Linear(hidden_dim -> V), weight shape [V, hidden_dim]
    #     if hasattr(base_model, "gen_head") and hasattr(base_model.gen_head, "weight"):
    #         return base_model.gen_head.weight

    #     raise RuntimeError("Cannot locate codebook/gen_head weights for KNN embeddings.")


    # 加载 KNN 邻居表
    def _load_multi_knn_tables(self, base_model: PreTrainedModel, device: torch.device):
        if (not self.multi_enable) or (self._multi_nbr_idx is not None):
            return

        # Try load from cache
        if self.multi_knn_cache_path is not None and os.path.exists(self.multi_knn_cache_path):
            try:
                ckpt = torch.load(self.multi_knn_cache_path, map_location="cpu", weights_only=True)
                nbr_idx = ckpt["nbr_idx"]
                nbr_w = ckpt["nbr_w"]
                self._multi_nbr_idx = nbr_idx.to(device=device, dtype=torch.long)
                self._multi_nbr_w = nbr_w.to(device=device, dtype=torch.float16)
                # 成功加载后同步一次，防止有的卡没加载完
                self.accelerator.wait_for_everyone()
                return
            except Exception as e:
                # 如果加载失败，打印日志并继续去构建
                if self.accelerator.is_main_process:
                    print(f"Warning: Failed to load KNN cache: {e}")
        
        raise RuntimeError("Run janus/src/gcpo/src/open_r1/build_knn_table.py at first, and set multi_knn_cache_path.")


    # 给单条样本序列（prompt+image tokens）算“每步预测 logits”（用于 Multi loss，必须带梯度）
    def _get_img_pred_logits(self, model_mm: PreTrainedModel, input_embeds, img_ids, attention_mask, b_group):
        """
        Return logits_pred for image token prediction:
          logits_pred: [B, T, V], where T = img_ids.size(1)
        """
        hidden_states = model_mm.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True
        ).hidden_states
        last_hidden = hidden_states[-1]  # [B, L, H] L=text+img

        # take last (T+1) positions corresponding to (image_start + T img tokens) states
        image_logits = model_mm.gen_head(last_hidden[:, -(img_ids.size(1) + 1):, :])  # [B, T+1, V]
        logits_pred = image_logits[:, :-1, :]  # [B, T, V] predict each img token
        # print(f'---------L747   logits_pred.device:{logits_pred.device}   prompt: {b_group} \n')
        return logits_pred


    def log_more_metrics(self, expanded_meta_datas, total_generated_tokens_img, rewards_per_func, loss_dict, advantages, device):

        tags = ['single_object', 'two_object', 'counting', 'colors', 'position', 'color_attr']
        num_tags = len(tags)
        tag_to_idx = {t: i for i, t in enumerate(tags)}

        local_correct = torch.zeros(num_tags, device=device, dtype=torch.long)
        local_total   = torch.zeros(num_tags, device=device, dtype=torch.long)



        # actor NLL per token: 分正负样本分别累计 (sum, count)
        local_actor_pos_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_actor_pos_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)
        local_actor_neg_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_actor_neg_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)
        # actor NLL per token: 不分正负的总体统计（更直接反映“当前采样轨迹在 actor 下有多常见”）
        local_actor_all_nll_sum = torch.zeros(num_tags, device=device, dtype=torch.float32)
        local_actor_all_cnt     = torch.zeros(num_tags, device=device, dtype=torch.long)


        # ref NLL per token: 分正负样本分别累计 (sum, count)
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

            # ref_per_token_logps: shape [T]，通常是 response 部分每 token 的 log p
            ref_logps = loss_dict['token-cot']['ref_per_token_logps'][i]  # tensor on device
            # 若包含 padding/非response token，请用 mask 过滤；这里假设 ref_logps 已仅为有效 token
            T = ref_logps.numel()
            if T == 0:
                continue

            ref_nll_per_token = (-ref_logps.sum()) / T  # NLL per token
            actor_nll_per_token = (-actor_logps.sum()) / T  # NLL per token
            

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

        # 跨卡求和
        g_actor_pos_sum = self.accelerator.reduce(local_actor_pos_nll_sum, reduction="sum")
        g_actor_pos_cnt = self.accelerator.reduce(local_actor_pos_cnt,     reduction="sum")
        g_actor_neg_sum = self.accelerator.reduce(local_actor_neg_nll_sum, reduction="sum")
        g_actor_neg_cnt = self.accelerator.reduce(local_actor_neg_cnt,     reduction="sum")

        ## 总体
        g_actor_all_sum = self.accelerator.reduce(local_actor_all_nll_sum, reduction="sum")
        g_actor_all_cnt = self.accelerator.reduce(local_actor_all_cnt,     reduction="sum")

        g_correct = self.accelerator.reduce(local_correct, reduction="sum")
        g_total   = self.accelerator.reduce(local_total,   reduction="sum")
        g_pos_sum = self.accelerator.reduce(local_pos_nll_sum, reduction="sum")
        g_pos_cnt = self.accelerator.reduce(local_pos_cnt,     reduction="sum")
        g_neg_sum = self.accelerator.reduce(local_neg_nll_sum, reduction="sum")
        g_neg_cnt = self.accelerator.reduce(local_neg_cnt,     reduction="sum")

        # 建议：只在主进程写 metrics，避免重复
        if self.accelerator.is_main_process:
            self._metrics[f"All_correctNUM"].append(g_correct.sum().item())
            self._metrics[f"All_NUM"].append(g_total.sum().item())
            for j, tag in enumerate(tags):
                # 各子任务回答正确的准确率
                if g_total[j].item() > 0:
                    self._metrics[f"subtask_{tag}"].append((g_correct[j].float() / g_total[j].float()).item())
                    self._metrics[f"subtask_correctNUM_{tag}"].append(g_correct[j].float().item())
                    self._metrics[f"subtask_NUM_{tag}"].append(g_total[j].float().item())

                # actor：子任务下，actor 认为“采到的轨迹”的可达性（越小越可达）
                if g_actor_pos_cnt[j].item() > 0:
                    self._metrics[f"actor_nll_pos/{tag}"].append((g_actor_pos_sum[j] / g_actor_pos_cnt[j].float()).item())

                if g_actor_neg_cnt[j].item() > 0:
                    self._metrics[f"actor_nll_neg/{tag}"].append((g_actor_neg_sum[j] / g_actor_neg_cnt[j].float()).item())

                # 可选：总体（不分正负，更直接反映当前采样分布的“常见程度/熵”）
                if g_actor_all_cnt[j].item() > 0:
                    self._metrics[f"actor_nll_all/{tag}"].append((g_actor_all_sum[j] / g_actor_all_cnt[j].float()).item())

                # 可选：正负分离度（与 ref 一样的定义：pos - neg；值越大表示“正样本在 actor 下越不常见”）
                if g_actor_pos_cnt[j].item() > 0 and g_actor_neg_cnt[j].item() > 0:
                    gap = (g_actor_pos_sum[j] / g_actor_pos_cnt[j].float()) - (g_actor_neg_sum[j] / g_actor_neg_cnt[j].float())
                    self._metrics[f"actor_nll_gap/{tag}"].append(gap.item())



                # 在子任务下，ref模型认为正样本的可达性
                # 越小：ref 越“觉得合理”，这类正样本通常更容易被采到、也更容易被 RL 推高到 pass@1--好
                # 越大：正样本在 ref 下越罕见，容易出现“偶尔成功但推不起来/学不稳”的现象--不好
                if g_pos_cnt[j].item() > 0:
                    self._metrics[f"ref_nll_pos/{tag}"].append((g_pos_sum[j] / g_pos_cnt[j].float()).item())

                # 在子任务下，ref模型认为负样本的可拒绝性
                # 越大：ref 越不觉得合理--好
                # 越小：不好
                if g_neg_cnt[j].item() > 0:
                    self._metrics[f"ref_nll_neg/{tag}"].append((g_neg_sum[j] / g_neg_cnt[j].float()).item())

                # 可选：正负分离度（越大说明“正例更不像ref”，更难采/更难推高 pass@1）
                if g_pos_cnt[j].item() > 0 and g_neg_cnt[j].item() > 0:
                    gap = (g_pos_sum[j] / g_pos_cnt[j].float()) - (g_neg_sum[j] / g_neg_cnt[j].float())
                    self._metrics[f"ref_nll_gap/{tag}"].append(gap.item())

        self._metrics["advantages"].append(self.accelerator.gather_for_metrics(advantages).mean().item())

    # soft loss
    def _compute_multi_loss(
        self,
        base_model_mm: PreTrainedModel,
        input_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        img_ids: torch.Tensor,
        rewards: torch.Tensor,
        group_size: int,
    ) -> torch.Tensor:
        """
        Compute composable soft-target Multi loss.
        Fixed to prevent deadlock by ensuring all ranks run forward pass.
        """
        device = self.accelerator.device
        N, T = img_ids.size(0), img_ids.size(1)
        n_groups = N // group_size
        if n_groups <= 0:
            # print('----------bug L900')
            return torch.zeros([], device=device, dtype=rewards.dtype)

        self._load_multi_knn_tables(base_model_mm, device=device) # self._multi_nbr_idx计算词表中每个词相邻的64个是哪些 [V,64]   self._multi_nbr_w 64个的权重
        if (self._multi_nbr_idx is None) or (self._multi_nbr_w is None):
            # print('----------bug L905')
            return torch.zeros([], device=device, dtype=torch.float32)

        L_multi = torch.zeros([], device=rewards.device, dtype=rewards.dtype)

        rewards_g = rewards.view(n_groups, group_size)
        img_ids_g = img_ids.view(n_groups, group_size, T)
        mean_rewards_g = rewards_g.mean(dim=-1)

        effective_n_groups = 0

        for b in range(n_groups):
            r = rewards_g[b]
            pos_idx = torch.nonzero(r > mean_rewards_g[b], as_tuple=False).squeeze(-1)
            n_pos = int(pos_idx.numel())
            
            # 只在有正样本时才走multi_loss，但deepspeed要求，即使没有为了同步也得走
            # 没有正样本的，假走
            is_valid_group = (n_pos > 0)

            # 如果有效，选最佳正样本；如果无效，选第0个作为 Dummy 输入以保持图结构一致
            if is_valid_group:
                best_j = int(r.argmax().item())
                w_pos = float(n_pos) / float(group_size)
                # alpha_0 = max(self.multi_alpha0_min, self.multi_rho0 * float(n_pos))
                alpha_0 = self.multi_alpha0
                effective_n_groups += 1
            else:
                best_j = 0
                w_pos = 0.0
                alpha_0 = 0.0
                # 虚拟的 pos_idx，防止下面索引报错，反正最后 Loss 会乘 0
                pos_idx = torch.zeros((1,), device=device, dtype=torch.long) 

            best_global = b * group_size + best_j

            # 【修复关键点】无论是否有效，都运行 Forward Pass
            # print(f'---------L937   rewards_g.device:{rewards_g.device}   prompt:{b}')
            logits_best = self._get_img_pred_logits(
                model_mm=base_model_mm,
                input_embeds=input_embeds[best_global:best_global + 1],
                img_ids=img_ids[best_global:best_global + 1],
                attention_mask=attention_mask[best_global:best_global + 1],
                b_group=b
            ) # [1, T, V]

            # # 为了 DDP 安全，即使无效也要让 logits_best 参与计算图（乘0即可）
            # # 如果不这样做，DDP可能会报 "parameters were not used in producing loss"
            # if not is_valid_group:
            #     L_multi = L_multi + (0.0 * logits_best.sum())
            #     continue

            # --- 以下逻辑仅针对有效组，变量基于上面准备好的 ---

            top2 = torch.topk(logits_best, k=2, dim=-1).values # 在词表中最高的2个
            delta_z = top2[..., 0] - top2[..., 1]
            w_t = torch.sigmoid((self.multi_margin0 - delta_z) / max(self.multi_margin_scale, 1e-6)).squeeze(0)
            lse = torch.logsumexp(logits_best, dim=-1).squeeze(0) # softmax分母的对数

            # Ref model forward (optional)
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
                    ) # [1,T,V]


            if not is_valid_group:
                z = logits_best.sum()
                if ref_logits_best is not None:
                    z = z + ref_logits_best.sum()
                L_multi = L_multi + (0.0 * z)
                continue

            # if (self.ref_model is not None) and (alpha_0 > 0):
            #     self.ref_model.eval()
            #     with torch.no_grad():  # 关键：不要 inference_mode
            #         # ref_logits_best = self._get_img_pred_logits(
            #         #     model_mm=self.ref_model,
            #         #     input_embeds=input_embeds[best_global:best_global + 1],
            #         #     img_ids=img_ids[best_global:best_global + 1],
            #         #     attention_mask=attention_mask[best_global:best_global + 1],
            #         # )

            #         sel_input_embeds, sel_attention_mask, sel_img_ids, owner, best_local = \
            #             select_global_best_and_broadcast(rewards, input_embeds, attention_mask, img_ids)

            #         # 关键：所有 rank 都对同一个 sel_* 跑 ref_model forward
            #         hidden_states = self._get_img_pred_logits(
            #             model_mm=self.ref_model,
            #             input_embeds=sel_input_embeds,
            #             img_ids=sel_img_ids,
            #             attention_mask=sel_attention_mask,
            #         )



            # if (self.ref_model is not None) and (alpha_0 > 0):
            #     with torch.inference_mode():
            #         ref_logits_best = self._get_img_pred_logits(
            #             model_mm=self.ref_model,
            #             input_embeds=input_embeds[best_global:best_global + 1],
            #             img_ids=img_ids[best_global:best_global + 1],
            #             attention_mask=attention_mask[best_global:best_global + 1],
            #         )
            
            pos_global = b * group_size + pos_idx
            
            # Loop over T steps
            group_loss = 0.0
            for t in range(T):
                # (A) Hard counts
                tok_pos_t = img_ids[pos_global, t]
                S_ids, counts = torch.unique(tok_pos_t, return_counts=True)
                counts = counts.to(dtype=torch.float32)

                # (B) KNN smoothing
                nbr_ids = self._multi_nbr_idx[S_ids]
                nbr_w = self._multi_nbr_w[S_ids].to(dtype=torch.float32)
                cw = (counts.unsqueeze(1) * nbr_w).reshape(-1)
                nid = nbr_ids.reshape(-1) # nid中可能会有重复的id，比如好几个token都跟某个token相关
                
                N_ids, inv = torch.unique(nid, return_inverse=True) # 去重
                tilde = torch.zeros((N_ids.numel(),), device=device, dtype=torch.float32)
                tilde.scatter_add_(0, inv, cw)

                U_ids = torch.unique(torch.cat([S_ids, N_ids], dim=0))
                pc = torch.zeros((U_ids.numel(),), device=device, dtype=torch.float32)

                posS = torch.searchsorted(U_ids, S_ids)
                pc[posS] += counts # 原本选中的id，直接用频次
                posN = torch.searchsorted(U_ids, N_ids)
                pc[posN] += float(self.multi_alpha_s) * tilde # 由相似性计算的id用 alpha_s * 相似权重

                # (C) Prior
                if alpha_0 > 0 and ref_logits_best is not None:
                    ref_logits_U = ref_logits_best[0, t, U_ids]
                    pi0 = torch.softmax(ref_logits_U, dim=-1) # 对选中的id在ref中的概率进行归一化
                    pc += float(alpha_0) * pi0.detach() # 软标签q_t(i)中参考模型的部分

                q = pc / (pc.sum() + 1e-12)
                logp_U = logits_best[0, t, U_ids] - lse[t] # 对第t个token，选中的词做log softmax shape:[选中的词数]  数值表示为softmax归一化的概率，取log    L_multi公式中的 log p_t(i)
                
                ce_t = -(q * logp_U).sum()
                group_loss = group_loss + (w_t[t] * ce_t) # 每次计算是对单个prompt中所有轨迹计算，因此不用对G循环。
            
            # Apply group weight
            L_multi = L_multi + (w_pos * group_loss) # 计算的是一个prompt的

        L_multi = L_multi / (float(T) * max(1.0, float(effective_n_groups))) # 以上loss是对T长度序列所有token计算的，太大，归一化。
        return L_multi



    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        # Geneval-style data
        if self.geneval_style:
            image_gen_prompt = [x["raw_prompt"] for x in inputs]
            meta_datas = [x["meta_datas"] for x in inputs]
            expanded_meta_datas = []
            for meta in meta_datas:
                expanded_meta_datas.extend([meta] * self.new_generations_image)
        elif getattr(self, "hps_grading_style", False):
            # grading: 按难度级别选择不同的 G (new_generations_image)
            image_gen_prompt = [x["raw_prompt"] for x in inputs]
            meta_datas = [x["meta_datas"] for x in inputs]
            # new_generations_image_str: 逗号分隔，对应 level_0..level_5
            g_list = [int(x) for x in self.new_generations_image_str.split(',')]
            selected_new_generations_image = {
                "level_0": g_list[0],
                "level_1": g_list[1],
                "level_2": g_list[2],
                "level_3": g_list[3],
                "level_4": g_list[4],
                "level_5": g_list[5],
            }
            # 同一 batch 来自同一难度文件（WeightedSingleFileBatchSampler 保证）
            self.new_generations_image = selected_new_generations_image[meta_datas[0]['dataset_source']]
        else:
            ## HPS data
            image_gen_prompt = [x["raw_prompt"] for x in inputs]
                    
        device = self.accelerator.device
        
        image_gen_prompt_list = []
        for i in range(len(image_gen_prompt)):
            gen_prompt = image_gen_prompt[i] 
            conversation = [
                {
                    "role": "User",
                    "content": gen_prompt,
                },
                {"role": "Assistant", "content": ""},
            ]
            sft_format = self.processing_class.apply_sft_template_for_multi_turn_prompts(
                conversations=conversation,
                sft_format=self.processing_class.sft_format,
                system_prompt="",
            )
            # sft_format = sft_format + vl_chat_processor.image_start_tag
            image_gen_prompt_list.append(sft_format)
        
        # add image start token at the end
        prompt_inputs = self.processing_class.tokenizer(
            text=image_gen_prompt_list,
            return_tensors="pt",
            padding=True,
            padding_side="right", # Right is better 
            add_special_tokens=True,
        ) # {'input_ids', 'attention_mask'}

        prompt_ids, attention_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        prompt_ids = prompt_ids.to('cuda')
        attention_mask = attention_mask.to('cuda')
        # # add image start token at the end
        prompt_ids = torch.cat([prompt_ids, prompt_ids.new_full((prompt_ids.size(0), 1), self.image_start_token_id)], dim=1)
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))], dim=1)

        # new_generations_image
        prompt_ids = prompt_ids.repeat_interleave(self.new_generations_image, dim=0)
        attention_mask = attention_mask.repeat_interleave(self.new_generations_image, dim=0)

        # Generate the image tokens
        # torch.cuda.empty_cache()

        torch.set_grad_enabled(False)
        loss_dict = {}
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model:
            unwrapped_model.language_model.config.use_cache = False
            unwrapped_model.language_model.gradient_checkpointing_disable()

            inputs_embeds = unwrapped_model.language_model.get_input_embeddings()(prompt_ids)
            pad_input_embeds = unwrapped_model.language_model.get_input_embeddings()(prompt_ids.new_full((1, 1), self.processing_class.pad_id))
            total_generated_tokens_img = []

            # Make cond and uncond inputs embeds and attention mask
            cond_inputs_embeds = inputs_embeds
            cond_attention_mask = attention_mask
            uncond_inputs_embeds = cond_inputs_embeds.clone()
            uncond_inputs_embeds[:, 1:-1] = pad_input_embeds
            
            inputs_embeds_img = torch.repeat_interleave(cond_inputs_embeds, 2, dim=0)
            inputs_embeds_img[1::2] = uncond_inputs_embeds
            attention_mask_img = torch.repeat_interleave(cond_attention_mask, 2, dim=0)
            attention_mask_img[1::2] = torch.ones_like(attention_mask_img[1::2])

            split_size = 32
            logits_list = []
            cos_sim_list = []
            for jj in range(0, inputs_embeds_img.shape[0], split_size):
                # print(f"Generating image {jj}")
                start = jj
                end = min(jj + split_size, inputs_embeds_img.shape[0])
                generated_tokens = torch.zeros(((end-start)//2, self.image_token_num_per_image), dtype=torch.int64).cuda()
                cur_inputs_embeds_img = inputs_embeds_img[start: end]
                cur_attention_mask_img = attention_mask_img[start: end]

                logits_item_list = []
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

                    logits = logit_uncond + self.cfg_weight * (logit_cond-logit_uncond)
                    logits_item_list.append(logits)

                    probs = torch.softmax(logits / self.image_gen_temperature, dim=-1)

                    next_token = torch.multinomial(probs, num_samples=1)
                    generated_tokens[:, k] = next_token.squeeze(dim=-1)

                    next_token = torch.cat([next_token.unsqueeze(dim=1), next_token.unsqueeze(dim=1)], dim=1).view(-1)
                    img_embeds = unwrapped_model.prepare_gen_img_embeds(next_token)
                    # img_embeds_clone = img_embeds[0::2].clone()
                    # embedding_size = img_embeds_clone.shape[-1]
                    # img_embeds_clone = img_embeds_clone.view(-1, self.new_generations_image, embedding_size)
                    # # [batch_size, num, embedding_size] -> [batch_size, num, num]
                    # cos_sim_matrix = F.cosine_similarity(
                    #     img_embeds_clone.unsqueeze(2),  # [batch_size, num, 1, embedding_size]
                    #     img_embeds_clone.unsqueeze(1),  # [batch_size, 1, num, embedding_size]
                    #     dim=-1
                    # )
                    # mask = ~torch.eye(self.new_generations_image, dtype=bool, device=cos_sim_matrix.device)  # [num, num]
                    # avg_cos_sim = cos_sim_matrix[:, mask].mean(dim=1)
                    # avg_cos_sim = torch.repeat_interleave(avg_cos_sim, self.new_generations_image, dim=0)# [batch_size]    
                    # cos_sim_list.append(avg_cos_sim)
                                    
                    cur_inputs_embeds_img = img_embeds.unsqueeze(dim=1)
                    cur_attention_mask_img = torch.cat([cur_attention_mask_img, cur_attention_mask_img.new_ones((cur_attention_mask_img.shape[0], 1), dtype=torch.int)], dim=1)

                    del logits, probs, logit_cond, logit_uncond, hidden_states, next_token

                logits_item_list = torch.stack(logits_item_list, dim=1)
                # logits_item_list = logits_item_list.permute(1, 0, 2)
                logits_list.append(logits_item_list)
                
                total_generated_tokens_img.append(generated_tokens)
        total_generated_tokens_img = torch.cat(total_generated_tokens_img, dim=0)
        # cos_sim_list = torch.stack(cos_sim_list, dim=1) # b, seq

        # ## entropy ##  
        # logits_list = torch.cat(logits_list)  
        # # print(logits_list.shape)
        # probs = torch.nn.functional.softmax(logits_list, dim=-1)
        # entropys = - (probs * torch.log(probs + 1e-12)).sum(dim=-1)
        
        # Calculate token-cot loss
        model.module.language_model.gradient_checkpointing_enable()
        torch.set_grad_enabled(True)
        # Get the logp for all the generated tokens
        input_embeds = torch.cat(
            [
                model.module.language_model.get_input_embeddings()(prompt_ids),
                model.module.prepare_gen_img_embeds(
                    total_generated_tokens_img
                )
            ],
            dim=1
        )
        attention_mask = torch.cat(
            [
                attention_mask,
                torch.ones_like(total_generated_tokens_img)
            ],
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
        per_token_logps = per_token_logps[:, prompt_length - 1 :]
        completion_mask = torch.ones_like(total_generated_tokens_img)



        if self.ref_model is not None:
            self.ref_model.eval()
            with torch.no_grad():  # 关键：不要 inference_mode
                ref_per_token_logps = self._get_per_token_logps(
                    self.ref_model,
                    input_embeds=input_embeds,
                    text_ids=None,
                    img_ids=total_generated_tokens_img,
                    attention_mask=attention_mask,
                )
            ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]
        else:
            ref_per_token_logps = torch.zeros_like(per_token_logps)




        # with torch.inference_mode():
        #     if self.ref_model is not None:
        #         self.ref_model.language_model.gradient_checkpointing_enable()
        #         ref_per_token_logps = self._get_per_token_logps(
        #             self.ref_model, 
        #             input_embeds=input_embeds,
        #             text_ids=None, 
        #             img_ids=total_generated_tokens_img, 
        #             attention_mask=attention_mask
        #         )
        #         ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1 :]
        #     else:
        #         # dummy ref_per_token_logps
        #         ref_per_token_logps = torch.zeros_like(per_token_logps)
        loss_dict['token-cot'] = {
            'per_token_logps': per_token_logps,
            'ref_per_token_logps': ref_per_token_logps,
            'completion_mask': completion_mask,
        }
        torch.set_grad_enabled(False)

        # torch.cuda.empty_cache()
        total_generated_tokens_img = total_generated_tokens_img.detach()

        # Generate the image
        with unwrap_model_for_generation(model.module.gen_vision_model, self.accelerator) as unwrapped_model:
            dec = unwrapped_model.decode_code(total_generated_tokens_img.to(dtype=torch.int), shape=[total_generated_tokens_img.shape[0], 8, self.img_size//self.patch_size, self.img_size//self.patch_size])
            # convert tensor to numpy array and ensure correct format
            dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
            # transpose if needed (B, C, H, W) -> (B, H, W, C)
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
                    safe_prompt = prompts[index].replace(" ", "_")
                    safe_prompt = safe_prompt.replace("/", "_")
                    image.save(os.path.join(save_dir, f"index_{index}_gpu_{global_rank}_{safe_prompt[:50]}.png"))


        # Compute the rewards
        prompts = [input["raw_prompt"] for input in inputs for _ in range(self.new_generations_image)]

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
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



                # with torch.inference_mode():
                #     rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                # Repeat all input columns (but "prompt" and "completion") to match the number of generations
                reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                for key in reward_kwargs:
                    for example in inputs:
                        # Repeat each value in the column for `num_generations` times
                        reward_kwargs[key].extend([example[key]] * self.new_generations_image * self.new_generations_image)
                if self.geneval_style:
                    output_reward_func = reward_func(prompts=prompts, images=images, good_image=None, num_generations=self.new_generations_image, geneval_meta_data=expanded_meta_datas, **reward_kwargs)
                else:
                    output_reward_func = reward_func(prompts=prompts, images=images, good_image=None, num_generations=self.new_generations_image, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        rewards = rewards_per_func.sum(dim=1)

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations * self.new_generations_image).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations * self.new_generations_image).std(dim=1)

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations * self.new_generations_image, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations * self.new_generations_image, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

        if self.geneval_style:
            self.log_more_metrics(expanded_meta_datas, total_generated_tokens_img, rewards_per_func, loss_dict, advantages, device)
        else:
            self._metrics["advantages"].append(self.accelerator.gather_for_metrics(advantages).mean().item())

        torch.set_grad_enabled(True)

        per_token_logps, ref_per_token_logps, completion_mask = [], [], []
        for key in ['token-cot']:
            if loss_dict[key]['per_token_logps'] is None:
                loss_dict[key]['loss'] = None
                continue
            per_token_logps.append(loss_dict[key]['per_token_logps'])
            ref_per_token_logps.append(loss_dict[key]['ref_per_token_logps'])
            completion_mask.append(loss_dict[key]['completion_mask'])
        per_token_logps = torch.cat(per_token_logps, dim=1)
        ref_per_token_logps = torch.cat(ref_per_token_logps, dim=1)
        completion_mask = torch.cat(completion_mask, dim=1)
        
        # ## GCPO
        # b, seq_list = entropys.shape
        # top_10_percent = int(seq_list * 0.1)

        # # initial mask
        # first_10_mask = torch.zeros_like(completion_mask, dtype=bool)
        # first_10_mask[:, :top_10_percent] = True
        
        # # entrpy gradient mask
        # entropy_mask = self.select_high_entropy_gradient_tokens_batch(entropys, topk_frac=0.1)
        # entropy_mask = entropy_mask.bool()

        # # similarity mask

        # cos_sim_valid = cos_sim_list.clone()
        # cos_sim_valid[entropy_mask | first_10_mask] = float('inf')
        # top_values, top_indices = torch.topk(cos_sim_valid, k=top_10_percent, dim=1, largest=False)
        # cos_sim_mask = torch.zeros_like(completion_mask, dtype=bool)
        # batch_indices = torch.arange(completion_mask.size(0)).unsqueeze(1).expand_as(top_indices)
        # cos_sim_mask[batch_indices, top_indices] = True

        # final_mask = entropy_mask | cos_sim_mask | first_10_mask

        # print("first_10_mask:", first_10_mask.sum(dim=-1))
        # print("entropy_mask:", entropy_mask.sum(dim=-1))
        # print("cos_sim_mask:", cos_sim_mask.sum(dim=-1))
        # print("final_mask:", final_mask.sum(dim=-1))
        # completion_mask[final_mask] = 0
        
        # completion_mask = 1 - completion_mask
        # print("completion_mask:", completion_mask.sum(dim=-1))
        
        # TODO: we cat each logp and completion_mask, and then compute the loss togeter
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1) 
        # advantages.shape: torch.Size([8])   per_token_logps.shape: torch.Size([8, 576])
        
        # dynamic advantage normalization
        log_ratio = per_token_logps - ref_per_token_logps
        coef_1 = torch.clamp(log_ratio, -0.5, 0.5)
        coef_1 = torch.exp(coef_1)   
        coef_1 = coef_1.cumsum(dim=-1) / torch.arange(1, coef_1.size(1)+1, dtype=coef_1.dtype, device=coef_1.device)
           
        per_token_loss = per_token_loss * coef_1
        # Compute the KL divergence between the model and the reference model
        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
        
        per_token_loss = -(per_token_loss - self.beta * self.beta_true * per_token_kl)
        loss = (per_token_loss * completion_mask).sum() / completion_mask.sum()

        # ==========================
        # Multi loss (NEW) insertion
        # ==========================
        if self.multi_enable and (self.multi_alpha > 0):
            group_size = int(self.num_generations * self.new_generations_image)
            # base_model: model.module is your MultiModalityCausalLM
            base_model_mm = model.module if hasattr(model, "module") else model

            L_multi = self._compute_multi_loss(
                base_model_mm=base_model_mm,
                input_embeds=input_embeds,              # you already built it above
                attention_mask=attention_mask,          # the concatenated mask (prompt+img)
                img_ids=total_generated_tokens_img,     # [N,T]
                rewards=rewards,                        # [N]
                group_size=group_size,
            )
            loss = loss + (self.multi_alpha * L_multi)

        mean_kl = ((per_token_kl * completion_mask).sum() / completion_mask.sum()).detach()
        # loss = loss.detach()
        # L_multi = L_multi.detach()

        g_Lm = dbg("gather L_multi", self.accelerator, L_multi.detach())
        g_kl = dbg("gather mean_kl", self.accelerator, mean_kl)
        g_ls = dbg("gather loss", self.accelerator, loss.detach())
        g_rw = dbg("gather rewards", self.accelerator, rewards.detach() if torch.is_tensor(rewards) else rewards)

        # 只在主进程 append（见第 4 节原因1）
        if self.accelerator.is_main_process:
            self._metrics["loss_multi"].append(g_Lm.mean().item())
            self._metrics["kl"].append(g_kl.mean().item())
            self._metrics["loss"].append(g_ls.mean().item())
            self._metrics["reward"].append(g_rw.mean().item())

        #     # optional logging
        #     self._metrics["loss_multi"].append(
        #         self.accelerator.gather_for_metrics(L_multi.detach()).mean().item()
        #     )


        # mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()
        # self._metrics[f"kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())
        # self._metrics[f"loss"].append(self.accelerator.gather_for_metrics(loss).mean().item())

        # # Log the metrics
        # # completion_length = self.accelerator.gather_for_metrics(loss_dict['semantic-cot']['completion_mask'].sum(1)).float().mean().item()
        # # self._metrics["completion_length"].append(completion_length)

        # reward_per_func = self.accelerator.gather_for_metrics(rewards_per_func).mean(0)
        # for i, reward_func in enumerate(self.reward_funcs):
        #     if isinstance(reward_func, PreTrainedModel):
        #         reward_func_name = reward_func.config._name_or_path.split("/")[-1]
        #     else:
        #         reward_func_name = reward_func.__name__
        #     self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        # self._metrics["reward"].append(self.accelerator.gather_for_metrics(rewards).mean().item())

        # self._metrics["reward_std"].append(self.accelerator.gather_for_metrics(std_grouped_rewards).mean().item())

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
        """
        Eval path that:
          1) generate images w/o grad
          2) compute rewards
          3) aggregate metrics across processes
          4) log scalar metrics through HF Trainer (-> SwanLab via report_to)
        """

        device = self.accelerator.device
        self.model.eval()

        # ---- accumulators ----
        total_reward_sum = 0.0
        total_reward_cnt = 0

        num_funcs = len(self.reward_funcs)
        per_func_sum = torch.zeros(num_funcs, dtype=torch.float64, device="cpu")
        per_func_cnt = 0

        reward_std_sum = 0.0
        reward_std_cnt = 0

        # for optional image saving
        last_images = None
        last_prompts_rep = None

        for batch in eval_dataloader:
            # your data_collator returns features as-is -> list[dict]
            inputs = batch

            # ---------- build prompts / metadata ----------
            geneval_style = getattr(self, "geneval_style", False) or getattr(self, "geneval_style", False)
            if geneval_style:
                image_gen_prompt = [x["raw_prompt"] for x in inputs]
                meta_datas = [x["meta_datas"] for x in inputs]
                expanded_meta_datas = []
                for meta in meta_datas:
                    expanded_meta_datas.extend([meta] * self.new_generations_image)
            else:
                image_gen_prompt = [x["raw_prompt"] for x in inputs]
                expanded_meta_datas = None

            # ---------- format to sft prompts ----------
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

            # add image start token
            prompt_ids = torch.cat(
                [prompt_ids, prompt_ids.new_full((prompt_ids.size(0), 1), self.image_start_token_id)],
                dim=1,
            )
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))],
                dim=1,
            )

            # repeat for multiple images per prompt
            prompt_ids = prompt_ids.repeat_interleave(self.new_generations_image, dim=0)
            attention_mask = attention_mask.repeat_interleave(self.new_generations_image, dim=0)

            # =========================================================
            # (A) Generate image tokens  [inference_mode]
            # =========================================================
            with torch.inference_mode():
                with unwrap_model_for_generation(self.model, self.accelerator) as unwrapped_model:
                    unwrapped_model.language_model.config.use_cache = True
                    unwrapped_model.language_model.gradient_checkpointing_disable()

                    inputs_embeds = unwrapped_model.language_model.get_input_embeddings()(prompt_ids)
                    pad_input_embeds = unwrapped_model.language_model.get_input_embeddings()(
                        prompt_ids.new_full((1, 1), self.processing_class.pad_id)
                    )

                    # CFG cond/uncond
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
                            dtype=torch.int64,
                            device=device,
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

                            next_token = torch.multinomial(probs, num_samples=1)  # (B,1)
                            generated_tokens[:, k] = next_token.squeeze(1)

                            # duplicate for cond/uncond
                            next_token2 = torch.cat([next_token.unsqueeze(1), next_token.unsqueeze(1)], dim=1).view(-1)
                            img_embeds = unwrapped_model.prepare_gen_img_embeds(next_token2)

                            cur_inputs_embeds_img = img_embeds.unsqueeze(1)
                            cur_attention_mask_img = torch.cat(
                                [cur_attention_mask_img, cur_attention_mask_img.new_ones((cur_attention_mask_img.size(0), 1))],
                                dim=1,
                            )

                        token_chunks.append(generated_tokens)

                    total_generated_tokens_img = torch.cat(token_chunks, dim=0)

            # =========================================================
            # (B) Decode tokens -> PIL images [inference_mode]
            # =========================================================
            base_model = self.model.module if hasattr(self.model, "module") else self.model

            with torch.inference_mode():
                with unwrap_model_for_generation(base_model.gen_vision_model, self.accelerator) as unwrapped_vision:
                    dec = unwrapped_vision.decode_code(
                        total_generated_tokens_img.to(dtype=torch.int),
                        shape=[
                            total_generated_tokens_img.shape[0],
                            8,
                            self.img_size // self.patch_size,
                            self.img_size // self.patch_size,
                        ],
                    )
                    dec = dec.to(torch.float32).cpu().numpy().transpose(0, 2, 3, 1)
                    dec = np.clip((dec + 1) / 2 * 255, 0, 255).astype(np.uint8)
                    images = [Image.fromarray(dec[i]) for i in range(dec.shape[0])]

            # optional: save a few images to disk for inspection
            if save_images and getattr(self, "img_save_dir", None) and (self.state.global_step % save_every_steps == 0):
                if self.accelerator.is_main_process:
                    save_dir = os.path.join(self.img_save_dir, f"{metric_key_prefix}-step-{self.state.global_step}")
                    os.makedirs(save_dir, exist_ok=True)

                    # prompts repeated by new_generations_image
                    prompts_rep = [x["raw_prompt"] for x in inputs for _ in range(self.new_generations_image)]
                    for idx in range(min(max_save_images, len(images))):
                        safe_prompt = prompts_rep[idx].replace(" ", "_").replace("/", "_")
                        images[idx].save(os.path.join(save_dir, f"idx_{idx}_{safe_prompt[:50]}.png"))

                self.accelerator.wait_for_everyone()

            # =========================================================
            # (C) Compute rewards (same custom reward API as training)
            # =========================================================
            prompts_rep = [x["raw_prompt"] for x in inputs for _ in range(self.new_generations_image)]
            rewards_per_func = torch.zeros(len(prompts_rep), len(self.reward_funcs), device=device)

            for i, (reward_func, reward_processing_class) in enumerate(zip(self.reward_funcs, self.reward_processing_classes)):
                if isinstance(reward_func, PreTrainedModel):
                    raise NotImplementedError(
                        "This eval path expects custom image-based reward funcs, not text RM models."
                    )
                else:
                    # repeat non-prompt columns if needed (match prompts_rep length)
                    reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                    for key in reward_kwargs:
                        for example in inputs:
                            reward_kwargs[key].extend([example[key]] * self.new_generations_image)

                    if geneval_style:
                        out = reward_func(
                            prompts=prompts_rep,
                            images=images,
                            good_image=None,
                            num_generations=self.new_generations_image,
                            geneval_meta_data=expanded_meta_datas,
                            **reward_kwargs,
                        )
                    else:
                        out = reward_func(
                            prompts=prompts_rep,
                            images=images,
                            good_image=None,
                            num_generations=self.new_generations_image,
                            **reward_kwargs,
                        )

                    rewards_per_func[:, i] = torch.as_tensor(out, dtype=torch.float32, device=device)

            rewards = rewards_per_func.sum(dim=1)

            # =========================================================
            # (D) Aggregate metrics (across processes)
            # =========================================================
            gathered_rewards = self.accelerator.gather_for_metrics(rewards)
            gathered_rewards_per_func = self.accelerator.gather_for_metrics(rewards_per_func)

            total_reward_sum += gathered_rewards.double().sum().item()
            total_reward_cnt += gathered_rewards.numel()

            per_func_sum += gathered_rewards_per_func.double().sum(dim=0).cpu()
            per_func_cnt += gathered_rewards_per_func.size(0)

            # grouped std (best-effort; keep consistent with your training code intent)
            group_size = int(getattr(self, "num_generations", 1) * self.new_generations_image)
            if group_size <= 0:
                group_size = self.new_generations_image
            if gathered_rewards.numel() % group_size != 0:
                group_size = self.new_generations_image

            if group_size > 0 and (gathered_rewards.numel() % group_size == 0):
                std_grouped = gathered_rewards.view(-1, group_size).std(dim=1)
                reward_std_sum += std_grouped.double().sum().item()
                reward_std_cnt += std_grouped.numel()

            last_images = images
            last_prompts_rep = prompts_rep

            # free big tensors early
            del total_generated_tokens_img, prompt_ids, attention_mask, rewards_per_func, rewards

        # ---------------- finalize metrics ----------------
        metrics = {}
        if total_reward_cnt > 0:
            metrics[f"{metric_key_prefix}_reward"] = total_reward_sum / total_reward_cnt

        if per_func_cnt > 0:
            for i, rf in enumerate(self.reward_funcs):
                name = rf.__class__.__name__ if not isinstance(rf, PreTrainedModel) else rf.config._name_or_path.split("/")[-1]
                metrics[f"{metric_key_prefix}_rewards/{name}"] = (per_func_sum[i].item() / per_func_cnt)

        if reward_std_cnt > 0:
            metrics[f"{metric_key_prefix}_reward_std"] = reward_std_sum / reward_std_cnt

        # ---------------- log via HF Trainer callbacks (-> SwanLab) ----------------
        # IMPORTANT: do NOT call self.log(...) (you override it and clear _metrics)
        # This calls the base Trainer.log and will be routed to SwanLab callback if report_to=["swanlab"].
        if self.accelerator.is_main_process:
            Trainer.log(self, metrics)

        return metrics

    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "eval",
    ):
        """
        Override HF Trainer.evaluate so eval won't call prediction_step/compute_loss.
        This mimics train_flux.py::eval().
        """
        self.in_eval = True
        self.model.eval()

        eval_dataloader = self.get_eval_dataloader(eval_dataset)
        metrics = self.evaluate_images(eval_dataloader, metric_key_prefix=metric_key_prefix)

        self.in_eval = False
        return metrics




    def select_high_entropy_gradient_tokens_batch(self, entropy_seq, topk_frac=0.1):
        B, N = entropy_seq.shape
        h = w = int(N ** 0.5)
        entropy_map = entropy_seq.view(B, h, w)  # [B, H, W]

        # Step 1: 5neighbor mean
        mean_map = torch.zeros_like(entropy_map)
        for i in range(h):
            for j in range(w):
                neighbors = [entropy_map[:, i, j]]
                if j > 0:
                    neighbors.append(entropy_map[:, i, j-1])
                if i > 0 and j > 0:
                    neighbors.append(entropy_map[:, i-1, j-1])
                if i > 0:
                    neighbors.append(entropy_map[:, i-1, j])
                if i > 0 and j < w-1:
                    neighbors.append(entropy_map[:, i-1, j+1])
                stacked = torch.stack(neighbors, dim=-1)
                mean_map[:, i, j] = stacked.mean(-1)

        # Step 2: central difference gradient
        dx = torch.zeros_like(mean_map)
        dy = torch.zeros_like(mean_map)
        dx[:, :, 1:-1] = (mean_map[:, :, 2:] - mean_map[:, :, :-2]) / 2
        dx[:, :, 0] = mean_map[:, :, 1] - mean_map[:, :, 0]
        dx[:, :, -1] = mean_map[:, :, -1] - mean_map[:, :, -2]
        dy[:, 1:-1, :] = (mean_map[:, 2:, :] - mean_map[:, :-2, :]) / 2
        dy[:, 0, :] = mean_map[:, 1, :] - mean_map[:, 0, :]
        dy[:, -1, :] = mean_map[:, -1, :] - mean_map[:, -2, :]
        grad_mag = torch.sqrt(dx ** 2 + dy ** 2)  # [B, H, W]

        grad_flat = grad_mag.view(B, -1)  # [B, N]
        N_valid = int(N * 0.8)
        offset = int(N * 0.1)
        selected_mask = torch.zeros_like(grad_flat)
        for b in range(B):
            grad_sub = grad_flat[b, offset:offset+N_valid]  # 80%
            k = int(N * topk_frac)
            k = min(k, grad_sub.shape[0])
            _, idx = torch.topk(grad_sub, k)
            selected_mask[b, offset + idx] = 1

        return selected_mask  # shape [B, N]
    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        # ===== time bookkeeping =====
        if hasattr(self, "_train_start_time"):
            elapsed_sec = time.time() - self._train_start_time
            # logs["time/elapsed_sec"] = elapsed_sec
            # logs["time/elapsed_min"] = elapsed_sec / 60.0
            logs["time/elapsed_hour"] = elapsed_sec / 3600.0

        # ===== step bookkeeping =====
        if hasattr(self, "state") and self.state is not None:
            logs["train/global_step"] = float(self.state.global_step)

        # if self.state.global_step > 0:
        #     logs["time/sec_per_step"] = elapsed_sec / self.state.global_step
        #     logs["time/step_per_sec"] = self.state.global_step / elapsed_sec

        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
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
