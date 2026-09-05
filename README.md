<div align="center">

# GR-GRPO: Graph-Diffused Credit for Autoregressive Image RL Alignment

**ECCV 2026**

Zheyu Zhang<sup>*</sup>, Peng-Tao Jiang<sup>*</sup>, Tianyi Zheng, Jian Zhang, Jinwei Chen, Bo Li<sup>†</sup>

vivo BlueImage Lab, vivo Mobile Communication Co., Ltd.

<sup>*</sup> Equal contribution &nbsp;&nbsp; <sup>†</sup> Corresponding author

</div>

## Overview

**GR-GRPO (Graph-Regularized GRPO)** is a sample-efficient reinforcement-learning method for **VQ-based autoregressive image generation**.

Standard GRPO assigns positive token-level credit only to the code IDs that are actually sampled. Under a small rollout group size \(G\), this produces sparse supervision even though nearby entries in a VQ codebook can represent locally substitutable visual content. Increasing \(G\) improves coverage, but directly increases rollout cost.

GR-GRPO addresses this **compute–coverage bottleneck** by diffusing positive token evidence over a precomputed codebook **K-nearest-neighbor (K-NN) graph**. The resulting graph-diffused soft targets provide denser token-level supervision **without additional rollouts**. A confidence-adaptive gate controls the diffusion strength, while a difficulty-aware rollout schedule allocates more sampling budget to harder prompts.

> **TL;DR:** GR-GRPO recovers much of the coverage benefit of large-group GRPO by sharing positive credit with locally substitutable VQ tokens, rather than paying for more rollouts.

![Alt text](img/framework.png)

## Highlights

- **Graph-diffused credit assignment.** Positive evidence from successful/high-scoring rollouts is propagated to nearby VQ codebook entries on a fixed K-NN graph.
- **No extra rollout cost for credit densification.** The graph regularizer operates on already collected trajectories.
- **Confidence-adaptive gating.** Diffusion is stronger when the policy is uncertain and suppressed when one token is already clearly preferred.
- **Difficulty-aware budget allocation.** Rollout group sizes are adjusted according to prompt difficulty.
- **Strong compute–performance trade-off.** On Janus-Pro-1B, GR-GRPO surpasses vanilla GRPO with \(G=64\) using approximately **4.6× less rollout time**.

## Method

### Motivation

For an autoregressive image generator, a visual token sequence is sampled from a discrete VQ codebook. Vanilla GRPO provides ID-specific credit to sampled tokens. However, neighboring code IDs can often be substituted with only small perceptual changes, which means a successful rollout provides evidence not only for the sampled ID but also for a local set of viable alternatives.

GR-GRPO turns this observation into structured token-level supervision.

```mermaid
flowchart LR
    A[Prompt] --> B[Small-group rollouts]
    B --> C[Positive / high-scoring rollouts]
    C --> D[Positive token counts]
    D --> E[VQ codebook K-NN graph]
    E --> F[Graph-diffused soft targets]
    F --> G[Confidence-adaptive gate]
    G --> H[Auxiliary graph CE loss]
    H --> I[GRPO + KL + graph regularization]

    J[Prompt difficulty] --> K[Difficulty-aware group size G(p)]
    K --> B
```

At token position \(t\), positive rollout evidence is first aggregated as counts \(c_t\). The evidence is then propagated to K-NN codebook neighbors to obtain \(\tilde c_t\), and a sparse soft target is constructed as

$$
\hat q_t(i)=c_t(i)+\alpha_s\tilde c_t(i), \qquad
q_t(i)=\frac{\hat q_t(i)}{\sum_{j\in U_t}\hat q_t(j)},
$$

where \(U_t\) contains the observed positive IDs and their graph neighbors.

The policy is regularized toward this target using

$$
\mathcal{L}_{\mathrm{GR}}
= -\frac{1}{G}\sum_{j\in\mathcal{P}}\sum_t g_t^{(j)}
\sum_{i\in U_t}q_t(i)\log\pi_\theta(i\mid x_{<t}^{(j)},p),
$$

where \(g_t^{(j)}\) is the confidence-adaptive gate. The final objective is

$$
\mathcal{L}
=\mathcal{L}_{\mathrm{GRPO}}
+\lambda_{\mathrm{KL}}\mathcal{L}_{\mathrm{KL}}
+\lambda_{\mathrm{GR}}\mathcal{L}_{\mathrm{GR}}.
$$

## Main Results

### GenEval

GR-GRPO consistently improves compositional alignment on the Janus-Pro backbone.

| Method | Overall ↑ | Single Obj. ↑ | Two Obj. ↑ | Counting ↑ | Color ↑ | Position ↑ | Color Attr. ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Janus-Pro-1B | 0.73 | 0.98 | 0.82 | 0.51 | 0.89 | 0.65 | 0.56 |
| Janus-Pro-1B + GRPO | 0.84 | 1.00 | 0.95 | 0.59 | 0.84 | 0.88 | **0.77** |
| GCPO-1B | 0.85 | 1.00 | 0.96 | 0.63 | 0.88 | 0.91 | 0.73 |
| **GR-GRPO-1B (Ours)** | **0.87** | **1.00** | **0.98** | **0.67** | **0.89** | **0.94** | 0.76 |
| Janus-Pro-7B | 0.80 | 0.99 | 0.89 | 0.59 | 0.90 | 0.79 | 0.66 |
| Janus-Pro-7B + GRPO | 0.87 | 0.99 | 0.92 | 0.71 | **0.94** | 0.92 | 0.73 |
| GCPO-7B | 0.90 | 0.99 | 0.95 | 0.90 | 0.90 | 0.95 | **0.76** |
| STAGE | 0.89 | 0.99 | 0.95 | 0.82 | 0.90 | 0.89 | **0.79** |
| **GR-GRPO-7B (Ours)** | **0.92** | **1.00** | **0.97** | **0.91** | 0.92 | **0.96** | 0.74 |

### DrawBench

GR-GRPO also improves preference/quality alignment under continuous HPSv2.1 reward training.

| Method | HPSv2.1 ↑ | DeQA ↑ | PickScore ↑ | ImageReward ↑ | Aesthetic ↑ | UniReward ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Janus-Pro-1B + GRPO | 27.22 | 3.72 | 21.71 | 0.73 | 6.04 | 2.80 |
| **GR-GRPO-1B (Ours)** | **27.55** | **3.76** | **21.73** | **0.74** | **6.06** | **2.85** |
| Janus-Pro-7B + GRPO | 27.52 | 3.68 | 22.11 | 0.92 | 5.99 | 3.06 |
| STAGE | 27.76 | 3.70 | 22.19 | 0.96 | 6.00 | **3.10** |
| **GR-GRPO-7B (Ours)** | **28.25** | **3.74** | **22.21** | **0.99** | **6.06** | 3.07 |

## Repository Structure

```text
GR-GRPO/
├── janus/
│   ├── configs/
│   │   └── deepspeed/              # DeepSpeed ZeRO configurations
│   ├── data/
│   │   ├── geneval/                # GenEval training/evaluation metadata
│   │   └── hps/                    # HPS / DrawBench metadata
│   ├── scripts/
│   │   └── train/                  # Training launch scripts
│   └── src/
│       ├── open_r1/                 # GR-GRPO training entry points
│       │   ├── build_knn_table.py   # Build VQ codebook K-NN graph
│       │   └── trainer/             # GR-GRPO trainers
│       ├── infer/                   # Generation and evaluation utilities
│       ├── janus/                   # Janus model components
│       ├── trl/                     # RL training utilities
│       └── utils/                   # Reward/evaluation utilities
└── README.md
```

## Installation

The code is built around **Janus-Pro**, PyTorch, Transformers, DeepSpeed, and TRL-style training utilities.

We recommend using a recent CUDA-enabled Linux environment and Python 3.10.

```bash
conda create -n gr-grpo python=3.10 -y
conda activate gr-grpo

# Install the CUDA-compatible PyTorch build for your machine first.
# Then install the core dependencies.
pip install transformers datasets accelerate deepspeed peft \
    numpy pillow requests packaging scipy tqdm fastapi uvicorn

# Recommended for training if supported by your CUDA/PyTorch setup.
pip install flash-attn --no-build-isolation
```

Add the repository sources to `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/janus/src:$PYTHONPATH"
```

> Exact package compatibility can depend on the PyTorch/CUDA stack. If you encounter Janus-specific dependency issues, please also refer to the official [Janus repository](https://github.com/deepseek-ai/Janus).

## Pretrained Models

GR-GRPO is evaluated with **Janus-Pro-1B** and **Janus-Pro-7B**.

You can download them from Hugging Face:

- [deepseek-ai/Janus-Pro-1B](https://huggingface.co/deepseek-ai/Janus-Pro-1B)
- [deepseek-ai/Janus-Pro-7B](https://huggingface.co/deepseek-ai/Janus-Pro-7B)

For example:

```bash
huggingface-cli download deepseek-ai/Janus-Pro-1B \
    --local-dir checkpoints/Janus-Pro-1B
```

## Build the Codebook K-NN Graph

GR-GRPO uses a fixed K-NN graph over VQ codebook embeddings. The graph can be precomputed once and reused during training.

```bash
export PYTHONPATH="$PWD/janus/src:$PYTHONPATH"

python janus/src/open_r1/build_knn_table.py \
    --model_id checkpoints/Janus-Pro-1B \
    --out checkpoints/nbr_table_k64.pt \
    --k 64 \
    --tau 0.07 \
    --chunk 1024 \
    --device cuda:0 \
    --load_dtype bfloat16 \
    --compute_dtype float16 \
    --trust_remote_code
```

The paper uses \(K=64\) as the default neighborhood size.

## Training on GenEval

The repository provides GenEval metadata under `janus/data/geneval/` and a training launcher under `janus/scripts/train/`.

Before launching training, update the model and K-NN cache paths in

```text
janus/scripts/train/run_grpo_geneval_8gpu_1B_Soft_0alpha0_eval_G8_grading.sh
```

Specifically, set:

```bash
QWEN_PATH="/path/to/Janus-Pro-1B"
```

and replace the placeholder passed to

```text
--multi_knn_cache_path
```

with the K-NN table generated above.

Then launch 8-GPU training:

```bash
bash janus/scripts/train/run_grpo_geneval_8gpu_1B_Soft_0alpha0_eval_G8_grading.sh
```

### GenEval reward service

During training, `janus/src/utils/reward_geneval.py` queries a GenEval verifier through the environment variable

```bash
export GENEVAL_REWARD_URL="http://127.0.0.1:18085"
```

The service should accept generated images and GenEval metadata and return per-image rewards. The official GenEval implementation is available at:

- [djghosh13/geneval](https://github.com/djghosh13/geneval)

## Inference

Generate images for GenEval metadata with a trained checkpoint:

```bash
export PYTHONPATH="$PWD/janus/src:$PYTHONPATH"

python janus/src/infer/inference_geneval.py batch \
    --model-path /path/to/checkpoint \
    --metadata-jsonl janus/data/geneval/evaluation_metadata.jsonl \
    --output-dir outputs/geneval \
    --dtype bfloat16 \
    --temperature 1.0 \
    --cfg 5.0 \
    --num-images 4 \
    --image-tokens 576 \
    --img-size 384 \
    --patch 16 \
    --seed 0
```

Additional utilities for batch checkpoint evaluation and DrawBench/HPS evaluation are provided under `janus/src/infer/`.


## Data and Evaluation

We evaluate on:

- **GenEval** for compositional text-to-image alignment.
- **DrawBench** for preference/quality alignment.

For DrawBench, the paper reports HPSv2.1, DeQA, PickScore, ImageReward, Aesthetic Score, and UnifiedReward. HPSv2.1 is also used as the continuous training reward in the DrawBench setting.

Useful upstream resources:

- [GenEval](https://github.com/djghosh13/geneval)
- [HPSv2](https://github.com/tgxs002/HPSv2)
- [Janus](https://github.com/deepseek-ai/Janus)

## Acknowledgements

This repository builds on and/or uses components from several open-source projects, including **Janus**, **TRL**, **GenEval**, **HPSv2**, **GroundingDINO**, and related evaluation toolkits. We thank the authors of these projects for making their work publicly available.

Please follow the licenses and usage terms of the corresponding upstream projects and model checkpoints.

## Citation

If you find GR-GRPO useful for your research, please consider citing:

```bibtex
@inproceedings{zhang2026grgrpo,
  title     = {GR-GRPO: Graph-Diffused Credit for Autoregressive Image RL Alignment},
  author    = {Zhang, Zheyu and Jiang, Peng-Tao and Zheng, Tianyi and Zhang, Jian and Chen, Jinwei and Li, Bo},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026}
}
```

## Contact

For questions about the code or paper, please open a GitHub issue.

