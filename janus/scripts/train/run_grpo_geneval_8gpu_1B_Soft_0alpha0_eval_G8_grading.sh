#!/bin/bash
export SWANLAB_MODE="disabled"
export GENEVAL_REWARD_URL="http://127.0.0.1:18085"

WORK_DIR="$(pwd)"
RUN_NAME="s1234-grpo-1B-Soft-0alpha0-G8-eval-4,64,64,64,4,4"

QWEN_PATH="${QWEN_PATH:-$WORK_DIR/checkpoints/Janus-Pro-1B}"
KNN_PATH="${KNN_PATH:-$WORK_DIR/checkpoints/nbr_table_k64.pt}"
HF_DATASET="$WORK_DIR/janus/data/geneval/geneval_train_metadata.jsonl"
EVAL_DATASET="$WORK_DIR/janus/data/geneval/eval_several.jsonl"
OUTPUT_MODEL_DIR="$WORK_DIR/janus/outputs/${RUN_NAME}_ckpt"
OUTPUT_IMAGE_DIR="$WORK_DIR/janus/outputs/${RUN_NAME}_img"

export PYTHONPATH="$WORK_DIR/janus/src":$PYTHONPATH

torchrun --nproc_per_node=8 \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="127.0.0.1" \
    --master_port="12345" \
janus/src/open_r1/grpo_soft_grading.py \
    --use_vllm False \
    --train_seed 1234 \
    --deepspeed "$WORK_DIR/janus/configs/deepspeed/zero3.json" \
    --output_dir $OUTPUT_MODEL_DIR \
    --model_name_or_path $QWEN_PATH \
    --dataset_name $HF_DATASET \
    --dataset_name_eval $EVAL_DATASET \
    --eval_strategy steps \
    --max_prompt_length 512 \
    --max_completion_length 1024 \
    --temperature 1.0 \
    --num_generations 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 1 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --report_to none \
    --gradient_checkpointing false \
    --attn_implementation flash_attention_2 \
    --max_steps 1600 \
    --run_name $RUN_NAME \
    --save_steps 50 \
    --eval_steps 50 \
    --new_generations_image 4,16,16,16,4,4 \
    --image_token_num_per_image 576 \
    --cfg_weight 5 \
    --reward_funcs geneval \
    --beta 0.01 \
    --tf32 true \
    --learning_rate 3e-6 \
    --img_save_dir $OUTPUT_IMAGE_DIR \
    --multi_alpha 0.05 \
    --multi_alpha_s 0.5 \
    --multi_alpha0 0 \
    --multi_knn_cache_path "$KNN_PATH"
