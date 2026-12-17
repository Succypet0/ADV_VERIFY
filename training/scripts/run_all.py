"""Run the full 5-stage ADV-VERIFY Skeptic training pipeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from train_utils import OUTPUT_DIR, ROOT, read_json

SCRIPTS_DIR = ROOT / "scripts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ADV-VERIFY 5-stage training pipeline.")
    parser.add_argument("--dry-run", action="store_true", help="Run locally on sample fixture with mocked GPU steps.")
    parser.add_argument("--input", default="", help="Optional path to full falsification_10k_sft.jsonl.")
    return parser.parse_args()


def run_step(index: int, total: int, script: str, label: str, extra_args: list[str]) -> None:
    print(f"\n{'=' * 70}\nStep {index}/{total} -- {label}\n{'=' * 70}", flush=True)
    cmd = [sys.executable, str(SCRIPTS_DIR / script), *extra_args]
    subprocess.run(cmd, cwd=SCRIPTS_DIR, check=True)


def main() -> None:
    args = parse_args()
    dry_flag = ["--dry-run"] if args.dry_run else []
    input_flag = ["--input", args.input] if args.input else []

    steps = [
        ("01_prepare_dataset.py", "Prepare dataset — validate schema, decontam & group-split", input_flag),
        ("02_baseline_eval.py", "Baseline — zero-shot Qwen2.5-Coder-7B Skeptic", dry_flag),
        ("03_train_qlora.py", "Train — 4-bit QLoRA SFTTrainer", dry_flag),
        ("04_evaluate_skeptic.py", "Evaluate — fine-tuned vs. zero-shot in SandboxRunner", dry_flag),
        ("05_build_training_report.py", "Report — Markdown summary & comparison chart", []),
    ]

    for idx, (script, label, extra) in enumerate(steps, start=1):
        run_step(idx, len(steps), script, label, extra)

    summary = read_json(OUTPUT_DIR / "skeptic_eval_results.json")
    print(f"\nPipeline complete! Falsification lift: {summary.get('falsification_lift', 0):+.2%}")


if __name__ == "__main__":
    main()
