"""Stage 5: Build Markdown training report and comparison chart from JSON receipts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_utils import CHARTS_DIR, OUTPUT_DIR, ensure_dirs, read_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build training_report.md and charts.")
    parser.add_argument("--stats", default=str(OUTPUT_DIR / "dataset_stats.json"))
    parser.add_argument("--train-metrics", default=str(OUTPUT_DIR / "train_metrics.json"))
    parser.add_argument("--eval-results", default=str(OUTPUT_DIR / "skeptic_eval_results.json"))
    parser.add_argument("--report-out", default=str(OUTPUT_DIR / "training_report.md"))
    return parser.parse_args()


def _save_comparison_chart(base: dict, ft: dict, out_path: Path) -> None:
    metrics = ["syntax_valid_rate", "falsification_rate", "harness_error_rate"]
    labels = ["Syntax Valid", "Falsification Rate", "Harness Error"]
    base_vals = [float(base.get(m, 0.0)) * 100 for m in metrics]
    ft_vals = [float(ft.get(m, 0.0)) * 100 for m in metrics]

    x = range(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([i - width / 2 for i in x], base_vals, width, label="Zero-Shot Baseline", color="#64748b")
    ax.bar([i + width / 2 for i in x], ft_vals, width, label="QLoRA Fine-Tuned", color="#0f766e")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("ADV-VERIFY Skeptic: Zero-Shot vs. 4-bit QLoRA")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_dirs()

    stats = read_json(Path(args.stats))
    train_m = read_json(Path(args.train_metrics))
    eval_r = read_json(Path(args.eval_results))

    base = eval_r.get("baseline", {})
    ft = eval_r.get("fine_tuned", {})

    chart_path = CHARTS_DIR / "skeptic_comparison.png"
    _save_comparison_chart(base, ft, chart_path)

    md = f"""# ADV-VERIFY Skeptic Training Report

> **Mode:** `{eval_r.get('mode', 'unknown')}`  
> *(Note: `dry_run_mock` uses the 20-row sample fixture locally. Real metrics come from Colab Free T4 runs.)*

## 1. Dataset & Leakage Guard (`falsification-10k`)
- **Input:** `{stats.get('input_path')}`
- **Valid Triples:** {stats.get('valid_rows')} (dropped syntax: {stats.get('dropped_syntax')}, dropped decontam: {stats.get('dropped_decontam')})
- **Group-Split (`base_task_id`):** {stats.get('train_rows')} train ({stats.get('train_groups')} groups) / {stats.get('val_rows')} val ({stats.get('val_groups')} groups)
- **Group Overlap:** **{stats.get('group_overlap')}** (must be 0)

## 2. QLoRA Training Summary
- **Base Model:** `{train_m.get('config', {}).get('base_model_id', 'Qwen/Qwen2.5-Coder-7B-Instruct')}`
- **Training Loss:** `{train_m.get('train_loss')}`
- **Global Steps:** `{train_m.get('global_step')}`

## 3. Zero-Shot Baseline vs. Fine-Tuned Skeptic

| Metric | Zero-Shot Baseline | QLoRA Fine-Tuned | Delta |
|---|---:|---:|---:|
| Syntax Valid Rate | {base.get('syntax_valid_rate', 0):.2%} | {ft.get('syntax_valid_rate', 0):.2%} | {(ft.get('syntax_valid_rate', 0) - base.get('syntax_valid_rate', 0)):+.2%} |
| **Falsification Rate (FR)** | **{base.get('falsification_rate', 0):.2%}** | **{ft.get('falsification_rate', 0):.2%}** | **{eval_r.get('falsification_lift', 0):+.2%}** |
| Harness Error Rate | {base.get('harness_error_rate', 0):.2%} | {ft.get('harness_error_rate', 0):.2%} | {(ft.get('harness_error_rate', 0) - base.get('harness_error_rate', 0)):+.2%} |

![Skeptic Comparison](charts/skeptic_comparison.png)
"""
    Path(args.report_out).write_text(md, encoding="utf-8")
    print(f"Wrote report to {args.report_out}")


if __name__ == "__main__":
    main()
