#!/usr/bin/env bash
# 8 卡并行生成 hps 训练集图片（每卡一个进程，按 index 取模分片）
# 用法：
#   bash janus/src/infer/run_generate_8gpu.sh
# 日志：每个分片写到 $OUT_DIR_ROOT/logs/shard{i}.log

set -e
export PYTHONPATH=$PYTHONPATH:janus/src/infer
# ============ 可配置参数 ============
MODEL_PATH="janus/outputs/grpo-hps-1B-Soft-0alpha0-G16-eval_ckpt/checkpoint-1600"
PROMPTS="janus/data/hps/hps_train_metadata.json"
OUT_DIR_ROOT="janus/outputs/drawbench_trainset"
NUM_IMAGES=4
NUM_SHARDS=8
SEED=0
CFG=5.0
TEMPERATURE=1.0
DTYPE="bfloat16"
SCRIPT="janus/src/infer/generate_drawbench_shard.py"
# ===================================

# 关键：把工作区内的 janus 修复版(Py3.11)放到最前面，避免解析到 Janus-main 旧版导致 attrdict 报错
export PYTHONPATH="janus/src:janus/src/infer:${PYTHONPATH}"

mkdir -p "${OUT_DIR_ROOT}/logs"

echo "Launching ${NUM_SHARDS} shards on ${NUM_SHARDS} GPUs..."

pids=()
for SHARD_ID in $(seq 0 $((NUM_SHARDS - 1))); do
    CUDA_VISIBLE_DEVICES=${SHARD_ID} \
    python "${SCRIPT}" \
        --model-path "${MODEL_PATH}" \
        --prompts "${PROMPTS}" \
        --out-dir "${OUT_DIR_ROOT}" \
        --num-images ${NUM_IMAGES} \
        --seed ${SEED} \
        --cfg ${CFG} \
        --temperature ${TEMPERATURE} \
        --dtype ${DTYPE} \
        --num-shards ${NUM_SHARDS} \
        --shard-id ${SHARD_ID} \
        --resume \
        > "${OUT_DIR_ROOT}/logs/shard${SHARD_ID}.log" 2>&1 &
    pids+=($!)
    echo "  -> shard ${SHARD_ID} on GPU ${SHARD_ID} (pid ${pids[-1]})"
done

echo "All shards launched. Waiting for completion..."

fail=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        echo "WARNING: process ${pid} exited with non-zero status."
        fail=1
    fi
done

if [ "${fail}" -eq 0 ]; then
    echo "All shards finished successfully."
else
    echo "Some shards failed. Check logs in ${OUT_DIR_ROOT}/logs/"
    exit 1
fi
