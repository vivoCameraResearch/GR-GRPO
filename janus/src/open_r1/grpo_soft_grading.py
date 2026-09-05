import os
from dataclasses import dataclass, field
from typing import Optional

from datasets import load_dataset
from open_r1.dataset import MultiGenevalPromptDataset
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config
from open_r1.trainer import JanusGRPOSoftGradingTrainer
from torch.utils.data import Dataset
import json
import random
import numpy as np
import torch
from transformers.trainer_pt_utils import AcceleratorConfig


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class GRPOConfig(GRPOConfig):
    """Configuration class for the GRPO training script."""
    train_datagrade_weights: str = field(
        default="0.07,0.2,0.2,0.2,0.18,0.15",
        metadata={"help": "Comma separated weights, e.g., '0.1,0.2,0.3'"}
    )
    new_generations_image: str = field(default='64,4,4,4,4,4', metadata={"help": "The number of new generations of image to generate"})
    image_token_num_per_image: int = field(default=576, metadata={"help": "The number of image tokens to generate"})
    cfg_weight: float = field(default=3.0, metadata={"help": "The cfg weight for image generation"})
    reasoning_prompt_path: Optional[str] = field(default='')
    img_size: int = field(default=384, metadata={"help": "The size of the image to generate"})
    patch_size: int = field(default=16, metadata={"help": "The patch size of the image to generate"})
    max_textcot_length: int = field(default=None, metadata={"help": "The maximum length of the text cot"})
    hps_ckpt_path: str = field(default=None, metadata={"help": "The path to the hps checkpoint"})
    git_ckpt_path: str = field(default=None, metadata={"help": "The path to the git checkpoint"})
    gdino_ckpt_path: str = field(default=None, metadata={"help": "The path to the gdino checkpoint"})
    gdino_config_path: str = field(default=None, metadata={"help": "The path to the gdino config"})
    orm_ckpt_path: str = field(default=None, metadata={"help": "The path to the orm checkpoint"})
    dinov2_ckpt_path: str = field(default=None, metadata={"help": "The path to the dinov2 checkpoint"})
    clip_ckpt_path: str = field(default=None, metadata={"help": "The path to the clip checkpoint"})
    pickscore_ckpt_path: str = field(default=None, metadata={"help": "The path to the pickscore checkpoint"})
    beta_true: float = field(
        default=0.01,
        metadata={"help": "beta control whether to use ref_model, =0 dont use. beta_true control whether to use KL loss."},
    )
    train_configs_type: str = field(default='1B', metadata={"help": "use which difficulty-split dataset"})

    # Multi loss config
    # L_multi = (1/TB) * sum_b [ w_pos^b * sum_t w_t^b * (-sum_{i in U_t} q^b_t(i) log p^b_t(i)) ]
    # q_t(i) ∝ c_t(i) + α_s * c̃_t(i) + α_0 * π^0_t(i)
    multi_enable: bool = field(default=True, metadata={"help": "Enable multi loss"})
    multi_alpha: float = field(default=0.05, metadata={"help": "L_multi overall weight"})
    multi_alpha_s: float = field(default=0.5, metadata={"help": "Neighbor smoothing strength α_s"})
    multi_alpha0: float = field(default=0.2, metadata={"help": "alpha0, ref distribution weight (prior weight)"})
    multi_pos_threshold: float = field(default=0.5, metadata={"help": "For 0/1 reward: >0.5 is positive"})
    multi_margin0: float = field(default=1.0, metadata={"help": "Margin m0 for w_t calculation: w_t = sigmoid((m0 - Δz_t)/s)"})
    multi_margin_scale: float = field(default=0.5, metadata={"help": "Scale parameter s for margin-based weight calculation"})
    multi_knn_cache_path: str = field(
        default="checkpoints/nbr_table_k64.pt",
        metadata={"help": "Path to the KNN neighbor table cache file, nbr_table.pt knn=64"})


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """Script arguments for the GRPO training script."""
    dataset_name_eval: str = field(default=None, metadata={"help": "Path to eval jsonl"})
    reward_funcs: list[str] = field(
        default_factory=lambda: ["hps", "git", "gdino", "orm", "dinov2", "pickscore", "geneval"],
        metadata={"help": "List of reward functions. Possible values: 'hps', 'git', 'gdino', 'orm', 'dinov2', 'pickscore', 'geneval'"}
    )
    img_save_dir: str = field(default=None, metadata={"help": "The path to the img save"})
    data_dir: str = field(default=None, metadata={"help": "The path to the img dir"})
    teacher_model_name_or_path: str = field(default="checkpoints/Janus-Pro-7B", metadata={"help": "Teacher path"})
    train_seed: int = field(default=42, metadata={"help": "Seed"})


reward_funcs_registry = {
    "hps": 'hps',
    'hps_compare': 'hps_compare',
    'git': 'git',
    'gdino': 'gdino',
    'orm': 'orm',
    'unify': 'unify',
    'dinov2': 'dinov2',
    'pickscore': 'pickscore',
    'geneval': 'geneval',
}


class GenevalPromptDataset(Dataset):
    def __init__(self, dataset, split='train'):
        self.file_path = dataset
        with open(self.file_path, 'r', encoding='utf-8') as f:
            self.metadatas = [json.loads(line) for line in f]
            self.prompts = [item['prompt'] for item in self.metadatas]

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        return {
            "prompt": [
                {"role": "User", "content": self.prompts[idx]},
                {"role": "Assistant", "content": ""},
            ],
            "raw_prompt": self.prompts[idx],
            "meta_datas": self.metadatas[idx],
        }

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["meta_datas"] for example in examples]
        return prompts, metadatas


def make_conversation(example):
    return {
        "prompt": [
            {"role": "User", "content": example["prompt"]},
            {"role": "Assistant", "content": ""},
        ],
        "raw_prompt": example["prompt"],
    }


def main(script_args, training_args, model_args):
    trainer_cls = JanusGRPOSoftGradingTrainer
    print("using: ", trainer_cls)

    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    print(script_args.reward_funcs)

    if script_args.reward_funcs == ["geneval"]:
        if training_args.train_configs_type == '7B':
            train_configs = [
                {"path": "janus/data/geneval/geneval_train_metadata_7B_split/acc0.jsonl", "label": "acc0"},
                {"path": "janus/data/geneval/geneval_train_metadata_7B_split/acc0_25.jsonl", "label": "acc0_25"},
                {"path": "janus/data/geneval/geneval_train_metadata_7B_split/acc25_50.jsonl", "label": "acc25_50"},
                {"path": "janus/data/geneval/geneval_train_metadata_7B_split/acc50_75.jsonl", "label": "acc50_75"},
                {"path": "janus/data/geneval/geneval_train_metadata_7B_split/acc75_100.jsonl", "label": "acc75_100"},
                {"path": "janus/data/geneval/geneval_train_metadata_7B_split/acc100.jsonl", "label": "acc100"},
            ]
        elif training_args.train_configs_type == '1B':
            train_configs = [
                {"path": "janus/data/geneval/geneval_train_metadata_1B_split/acc0.jsonl", "label": "acc0"},
                {"path": "janus/data/geneval/geneval_train_metadata_1B_split/acc0_25.jsonl", "label": "acc0_25"},
                {"path": "janus/data/geneval/geneval_train_metadata_1B_split/acc25_50.jsonl", "label": "acc25_50"},
                {"path": "janus/data/geneval/geneval_train_metadata_1B_split/acc50_75.jsonl", "label": "acc50_75"},
                {"path": "janus/data/geneval/geneval_train_metadata_1B_split/acc75_100.jsonl", "label": "acc75_100"},
                {"path": "janus/data/geneval/geneval_train_metadata_1B_split/acc100.jsonl", "label": "acc100"},
            ]
        dataset = MultiGenevalPromptDataset(train_configs)

        dataset_eval = GenevalPromptDataset(script_args.dataset_name_eval, 'train') \
            if os.path.exists(script_args.dataset_name_eval) else None

        trainer = trainer_cls(
            model=model_args.model_name_or_path,
            reward_funcs=reward_funcs,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=dataset_eval if training_args.eval_strategy != "no" else None,
            peft_config=get_peft_config(model_args),
            attn_implementation=model_args.attn_implementation,
            script_args=script_args,
        )
    else:
        if script_args.dataset_name.endswith('.csv'):
            suffix = 'csv'
        elif script_args.dataset_name.endswith('.json'):
            suffix = 'json'
        elif script_args.dataset_name.endswith('.parquet'):
            suffix = 'parquet'
        dataset = load_dataset(suffix, data_files=script_args.dataset_name)
        dataset = dataset.map(make_conversation)

        trainer = trainer_cls(
            model=model_args.model_name_or_path,
            reward_funcs=reward_funcs,
            args=training_args,
            train_dataset=dataset[script_args.dataset_train_split],
            eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
            peft_config=get_peft_config(model_args),
            attn_implementation=model_args.attn_implementation,
            script_args=script_args,
        )

    trainer.img_save_dir = script_args.img_save_dir
    trainer.geneval_style = script_args.reward_funcs == ["geneval"]

    trainer.train()
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    if getattr(training_args, "accelerator_config", None) is None:
        training_args.accelerator_config = AcceleratorConfig(dispatch_batches=False)
    else:
        training_args.accelerator_config.dispatch_batches = False
    seed_all(script_args.train_seed)
    main(script_args, training_args, model_args)
