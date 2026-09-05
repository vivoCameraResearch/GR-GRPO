#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import time
import argparse
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional, Dict


def parse_args():
    p = argparse.ArgumentParser("Batch evaluate all checkpoints with auto_inference_geneval.py")
    p.add_argument(
        "--ckpt_root",
        type=str,
        default="./janus/outputs/grpo-1B-Init-G64_ckpt",
        help="Directory that contains checkpoint-* subfolders",
    )
    p.add_argument(
        "--model_name",
        type=str,
        default="grpo-1B-Init-G64_ckpt",
        help="The folder name inside janus/outputs/ (same as in auto_inference_geneval.py --model_name)",
    )
    p.add_argument(
        "--auto_script",
        type=str,
        default="./janus/src/infer/auto_inference_geneval.py",
        help="Path to your existing auto_inference_geneval.py",
    )
    p.add_argument(
        "--num_gpus",
        type=int,
        default=1,
        help="Number of GPUs for parallel evaluation (each checkpoint uses 1 GPU)",
    )
    p.add_argument(
        "--steps",
        type=str,
        default=None,
        help="Comma-separated step numbers to evaluate, e.g. '50,100,150'. If not set, evaluate all.",
    )
    p.add_argument(
        "--dry_run",
        action="store_true",
        help="Only print what would be executed, do not run.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Skip checkpoints that already have score_summary.txt under janus/visualize/...",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Run even if score_summary.txt exists (overrides --resume).",
    )
    p.add_argument(
        "--log_dir",
        type=str,
        default=None,
        help="Where to write logs. Default: <ckpt_root>/geneval_logs",
    )
    return p.parse_args()


def find_checkpoints(ckpt_root: Path, steps_filter: Optional[set] = None) -> List[Tuple[int, Path]]:
    """Return sorted list of (step:int, ckpt_dir:Path) for checkpoint-*."""
    pat = re.compile(r"^checkpoint-(\d+)$")
    items = []
    for child in ckpt_root.iterdir():
        if not child.is_dir():
            continue
        m = pat.match(child.name)
        if m:
            step = int(m.group(1))
            if steps_filter is None or step in steps_filter:
                items.append((step, child))
    items.sort(key=lambda x: x[0])
    return items


def expected_summary_path(model_name: str, step: int) -> Path:
    """
    Based on auto_inference_geneval.py naming:
      OUTPUT_DIR_NAME = f"geneval-{model_name}-checkpoint-{step}"
      VISUALIZE_DIR = <JANUS_ROOT>/visualize/<OUTPUT_DIR_NAME>
      TXT_RESULT_FILE = <VISUALIZE_DIR>/score_summary.txt
    """
    repo_root = Path(__file__).resolve().parents[3]
    janus_root = repo_root / "janus"
    output_dir_name = f"geneval-{model_name}-checkpoint-{step}"
    visualize_dir = janus_root / "visualize" / output_dir_name
    return visualize_dir / "score_summary.txt"


def launch_one(
    auto_script: Path,
    model_name: str,
    step: int,
    log_dir: Path,
    gpu_id: int,
) -> Tuple[subprocess.Popen, object, Path]:
    """Launch one checkpoint evaluation on a specific GPU. Returns (proc, file_handle, log_file)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"ckpt-{step}.log"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cmd = [
        "python", str(auto_script),
        "--step", str(step),
        "--model_name", model_name,
    ]

    print(f"\n=== Launching checkpoint-{step} on GPU {gpu_id} ===")
    print("CMD:", " ".join(cmd))
    print("LOG:", str(log_file))

    f = open(log_file, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=f,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
    )
    return proc, f, log_file


def main():
    args = parse_args()

    # Parse steps filter
    steps_filter = None
    if args.steps:
        steps_filter = set(int(s.strip()) for s in args.steps.split(","))

    ckpt_root = Path(args.ckpt_root).resolve()
    auto_script = Path(args.auto_script).resolve() if os.path.isabs(args.auto_script) else (Path.cwd() / args.auto_script).resolve()

    if not ckpt_root.exists():
        raise FileNotFoundError(f"ckpt_root not found: {ckpt_root}")
    if not auto_script.exists():
        raise FileNotFoundError(f"auto_script not found: {auto_script}")

    log_dir = Path(args.log_dir).resolve() if args.log_dir else (ckpt_root / "geneval_logs")

    ckpts = find_checkpoints(ckpt_root, steps_filter)
    if not ckpts:
        print(f"No checkpoint-* folders found under: {ckpt_root}")
        if steps_filter:
            print(f"(filtered by steps: {sorted(steps_filter)})")
        return

    num_gpus = args.num_gpus
    print(f"Found {len(ckpts)} checkpoints under: {ckpt_root}")
    if steps_filter:
        print(f"Filtered steps: {sorted(steps_filter)}")
    print(f"Using model_name: {args.model_name}")
    print(f"Using auto_script: {auto_script}")
    print(f"GPUs: {num_gpus}")
    print(f"Logs -> {log_dir}")
    if args.dry_run:
        print("DRY RUN enabled: will not execute.")

    # ---------- Dry run: just print ----------
    if args.dry_run:
        for i, (step, _ckpt_dir) in enumerate(ckpts):
            gpu_id = i % num_gpus
            summary_path = expected_summary_path(args.model_name, step)
            skip = args.resume and (not args.force) and summary_path.exists()
            status = "SKIP" if skip else "RUN"
            print(f"  [{status}] checkpoint-{step} -> GPU {gpu_id}")
        print("\n(Dry run, no execution)")
        return

    # ---------- Build task queue ----------
    pending: List[Tuple[int, Path]] = []
    skipped: List[int] = []
    for step, ckpt_dir in ckpts:
        summary_path = expected_summary_path(args.model_name, step)
        if args.resume and (not args.force) and summary_path.exists():
            print(f"  --- Skip checkpoint-{step} (already has summary): {summary_path}")
            skipped.append(step)
        else:
            pending.append((step, ckpt_dir))

    if not pending:
        print("\nAll checkpoints already have summaries. Nothing to do.")
        return

    print(f"\nTo run: {len(pending)} checkpoints, {len(skipped)} skipped.")

    # ---------- Multi-GPU parallel execution ----------
    # running: gpu_id -> (proc, file_handle, step, log_file)
    running: Dict[int, Tuple[subprocess.Popen, object, int, Path]] = {}
    failed: List[Tuple[int, int]] = []
    completed: List[int] = []
    gpu_rr = 0  # round-robin counter for GPU assignment

    while pending or running:
        # Launch new processes on free GPUs
        free_gpus = [g for g in range(num_gpus) if g not in running]
        while free_gpus and pending:
            gpu_id = free_gpus.pop(0)
            step, _ckpt_dir = pending.pop(0)
            proc, f, log_file = launch_one(auto_script, args.model_name, step, log_dir, gpu_id)
            running[gpu_id] = (proc, f, step, log_file)

        if not running:
            continue

        # Poll every 3 seconds
        time.sleep(3)

        finished_gpus = []
        for gpu_id, (proc, f, step, log_file) in running.items():
            ret = proc.poll()
            if ret is not None:
                f.close()
                if ret != 0:
                    failed.append((step, ret))
                    print(f"  !!! checkpoint-{step} FAILED (rc={ret}) on GPU {gpu_id}. See: {log_file}")
                else:
                    completed.append(step)
                    summary_path = expected_summary_path(args.model_name, step)
                    print(f"  +++ checkpoint-{step} OK on GPU {gpu_id}. Summary: {summary_path}")
                finished_gpus.append(gpu_id)

        for gpu_id in finished_gpus:
            del running[gpu_id]

    # ---------- Summary ----------
    print("\n========== DONE ==========")
    print(f"Total checkpoints found: {len(ckpts)}")
    print(f"Skipped (already done):  {len(skipped)} -> {skipped[:20]}{'...' if len(skipped) > 20 else ''}")
    print(f"Completed:               {len(completed)} -> {completed[:20]}{'...' if len(completed) > 20 else ''}")
    print(f"Failed:                  {len(failed)}")
    if failed:
        for step, rc in failed:
            print(f"  - checkpoint-{step}: rc={rc} (see log: {log_dir / f'ckpt-{step}.log'})")


if __name__ == "__main__":
    main()
