import os
import subprocess
import sys
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Automated GenEval evaluation script")
    parser.add_argument("--step", type=str, required=True, help="Checkpoint step number (e.g., 700)")
    parser.add_argument("--model_name", type=str, 
                        default="grpo-7B-Soft-0alpha0-G8-eval-4,16,16,16,4,4-7Btrainconfig_ckpt",
                        help="The folder name of the model inside janus/outputs/")
    return parser.parse_args()

# Conda environment root can be overridden for different machines.
CONDA_ENVS_PATH = os.environ.get("CONDA_ENVS_PATH", os.path.expanduser("~/miniconda3/envs"))

def get_python_path(env_name):
    """直接获取指定环境的 python 可执行文件绝对路径"""
    python_path = os.path.join(CONDA_ENVS_PATH, env_name, "bin", "python")
    if not os.path.exists(python_path):
        # 尝试备用路径 (有些系统可能是 bin/python3)
        python_path = os.path.join(CONDA_ENVS_PATH, env_name, "bin", "python3")
        if not os.path.exists(python_path):
            raise FileNotFoundError(f"❌ 找不到环境 {env_name} 的 Python 解释器: {python_path}")
    return python_path

# ================= 辅助函数 (已移除 conda activate) =================

def run_cmd_live(python_exe, script_path, args_str, cwd=None):
    """使用指定的 python 解释器运行脚本 (实时输出)"""
    # 构造命令：/path/to/env/python script.py args...
    command = f"{python_exe} {script_path} {args_str}"
    
    print(f"\n[Running Command]: {command}")
    subprocess.run(command, shell=True, executable='/bin/bash', cwd=cwd, check=True)

def run_cmd_capture(python_exe, script_path, args_str, cwd=None):
    """使用指定的 python 解释器运行脚本 (捕获输出)"""
    command = f"{python_exe} {script_path} {args_str}"
    
    print(f"\n[Running Command]: {command}")
    result = subprocess.run(
        command, 
        shell=True, 
        executable='/bin/bash', 
        cwd=cwd, 
        check=True,
        text=True,
        capture_output=True 
    )
    return result.stdout

# ================= 主逻辑 =================

def main():
    args = parse_args()

    # 1. Resolve paths from the repository location instead of a machine-specific absolute path.
    PROJECT_ROOT = Path(__file__).resolve().parents[3]
    JANUS_ROOT = PROJECT_ROOT / "janus"
    GENEVAL_ROOT = Path(os.environ.get("GENEVAL_ROOT", PROJECT_ROOT / "third_party" / "geneval"))

    # 2. 准备 Python 解释器路径 (直接指向对应环境)
    PYTHON_TRANS = get_python_path("trans450vllm")
    PYTHON_GENEVAL = get_python_path("geneval2")
    
    print(f"使用的环境解释器:")
    print(f"  - Step 1: {PYTHON_TRANS}")
    print(f"  - Step 2: {PYTHON_GENEVAL}")

    # 3. 动态构建路径
    CKPT_NAME = f"checkpoint-{args.step}"
    MODEL_PATH_IN = os.path.join(JANUS_ROOT, "outputs", args.model_name, CKPT_NAME)

    OUTPUT_DIR_NAME = f"geneval-{args.model_name}-{CKPT_NAME}"
    VISUALIZE_DIR = os.path.join(JANUS_ROOT, "visualize", OUTPUT_DIR_NAME)

    JSONL_FILE = os.path.join(VISUALIZE_DIR, f"{OUTPUT_DIR_NAME}.jsonl")
    TXT_RESULT_FILE = os.path.join(VISUALIZE_DIR, "score_summary.txt")

    # 4. 其他参数
    METADATA = os.path.join(GENEVAL_ROOT, "prompts/evaluation_metadata.jsonl")
    GENEVAL_WEIGHTS = os.path.join(GENEVAL_ROOT, "weights")
    MMDET_CONFIG = os.path.join(GENEVAL_ROOT, "mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py")

    # 检查 Checkpoint
    if not os.path.exists(MODEL_PATH_IN):
        print(f"❌ 错误: 找不到 Checkpoint 路径: {MODEL_PATH_IN}")
        sys.exit(1)

    # --- Step 1: Generate Images (使用 trans450vllm) ---
    print(f"\n>>> Step 1: Generating Images for Step {args.step}...")
    script_1 = os.path.join(JANUS_ROOT, 'src/infer/inference_geneval.py')
    args_1 = (
        f"batch "
        f"--model-path {MODEL_PATH_IN} "
        f"--metadata-jsonl {METADATA} "
        f"--output-dir {VISUALIZE_DIR} "
        f"--dtype bfloat16 --temperature 1.0 --cfg 5.0 "
        f"--num-images 4 --image-tokens 576 --img-size 384 --patch 16 "
        f"--seed 0"
    )
    if not os.path.exists(VISUALIZE_DIR):
        run_cmd_live(PYTHON_TRANS, script_1, args_1)

    # --- Step 2: Evaluate Images (使用 geneval2) ---
    print(f"\n>>> Step 2: Evaluating Images...")
    script_2 = "evaluation/evaluate_images.py"
    args_2 = (
        f"{VISUALIZE_DIR} "
        f"--outfile {JSONL_FILE} "
        f"--model-path {GENEVAL_WEIGHTS} "
        f"--model-config {MMDET_CONFIG}"
    )
    run_cmd_live(PYTHON_GENEVAL, script_2, args_2, cwd=GENEVAL_ROOT)

    # --- Step 3: Summary (使用 geneval2) ---
    print(f"\n>>> Step 3: Summarizing Scores...")
    script_3 = "evaluation/summary_scores.py"
    args_3 = f"{JSONL_FILE}"
    
    try:
        output_text = run_cmd_capture(PYTHON_GENEVAL, script_3, args_3, cwd=GENEVAL_ROOT)
        
        print("-" * 30)
        print("Summary Result:")
        print(output_text)
        print("-" * 30)
        
        with open(TXT_RESULT_FILE, "w", encoding="utf-8") as f:
            f.write(output_text)
            
        print(f"✅ Summary saved to: {TXT_RESULT_FILE}")
        
    except subprocess.CalledProcessError as e:
        print(f"❌ Step 3 Failed: {e.stderr}")

if __name__ == "__main__":
    main()