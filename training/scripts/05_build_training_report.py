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
    parser.add_argument("--chart-out", default="", help="Optional path for comparison PNG chart.")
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
    cfg = train_m.get("config", {})
    hw = train_m.get("hardware", {})
    h2h = eval_r.get("head_to_head", {})

    report_out_path = Path(args.report_out)
    if args.chart_out:
        chart_path = Path(args.chart_out)
    elif report_out_path.resolve().parent != OUTPUT_DIR.resolve():
        chart_path = report_out_path.parent / "charts" / "skeptic_comparison.png"
    else:
        chart_path = CHARTS_DIR / "skeptic_comparison.png"
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    _save_comparison_chart(base, ft, chart_path)

    ft_syntax = float(ft.get("syntax_valid_rate", 0.0))
    ft_harness = float(ft.get("harness_error_rate", 0.0))
    lift = float(eval_r.get("falsification_lift", 0.0))

    pass_syntax = "PASS" if ft_syntax >= 0.95 else "FAIL"
    pass_lift = "PASS" if lift >= 0.15 else "FAIL"
    pass_harness = "PASS" if ft_harness < 0.05 else "FAIL"

    hw_line = ""
    if hw:
        hw_line = (
            f"\n- **Hardware Profile:** `{hw.get('gpu_name', 'unknown')}` "
            f"(`{hw.get('gpu_vram_gb', 0)} GB`, `{hw.get('compute_dtype', 'float16')}`, "
            f"effective batch `{hw.get('effective_batch_size', 8)}`)"
        )
    params_line = ""
    if train_m.get("trainable_params"):
        params_line = (
            f"\n- **Trainable Parameters:** `{train_m['trainable_params']:,}` / "
            f"`{train_m.get('all_params', 0):,}` (`{train_m.get('trainable_pct', 0):.4f}%`)"
        )
    eval_loss_line = (
        f"\n- **Validation Token Loss:** `{train_m['eval_loss']}`"
        if train_m.get("eval_loss") is not None
        else ""
    )

    h2h_section = ""
    if h2h and h2h.get("paired_rows", 0) > 0:
        h2h_section = f"""
## 4. Head-to-Head Outcome Flips (`N = {h2h['paired_rows']}` Exact Paired Triples)
- **Bugs Newly Caught (`missed -> falsified`):** **{h2h.get('bugs_newly_caught', 0)}**
- **Retained Catches (`falsified -> falsified`):** {h2h.get('retained_catches', 0)}
- **Regressions (`falsified -> missed/error`):** {h2h.get('regressions', 0)}
- **Still Missed:** {h2h.get('still_missed', 0)}
"""

    md = f"""# ADV-VERIFY Skeptic Training Report

> **Mode:** `{eval_r.get('mode', 'unknown')}` | **Exact Baseline ID Lock:** `{eval_r.get('aligned_to_baseline_ids', False)}` (`N = {ft.get('total_eval', 0)}`)  
> *(Note: `dry_run_mock` uses the 20-row sample fixture locally. Real metrics come from Colab GPU runs.)*

## 1. Dataset & Leakage Guard (`falsification-10k`)
- **Input:** `{stats.get('input_path')}`
- **Valid Triples:** {stats.get('valid_rows')} (dropped syntax: {stats.get('dropped_syntax')}, dropped decontam: {stats.get('dropped_decontam')})
- **Group-Split (`base_task_id`):** {stats.get('train_rows')} train ({stats.get('train_groups')} groups) / {stats.get('val_rows')} val ({stats.get('val_groups')} groups)
- **Group Overlap:** **{stats.get('group_overlap')}** (must be 0)

## 2. QLoRA Training Summary
- **Base Model:** `{cfg.get('base_model_id', 'Qwen/Qwen2.5-Coder-7B-Instruct')}` (`r={cfg.get('lora_r', 16)}`, `alpha={cfg.get('lora_alpha', 32)}`, `epochs={cfg.get('num_train_epochs', 2)}`){hw_line}{params_line}
- **Training Loss:** `{train_m.get('train_loss')}`{eval_loss_line}
- **Global Steps:** `{train_m.get('global_step')}` (Runtime: `{train_m.get('runtime_seconds', 'n/a')}s`)

## 3. Zero-Shot Baseline vs. Fine-Tuned Skeptic

| Metric | Zero-Shot Baseline | QLoRA Fine-Tuned | Delta | Tier 1 Target | Status |
|---|---:|---:|---:|---|---:|
| Syntax Valid Rate | {base.get('syntax_valid_rate', 0):.2%} | {ft_syntax:.2%} | {(ft_syntax - base.get('syntax_valid_rate', 0)):+.2%} | `>= 95.00%` | **{pass_syntax}** |
| **Falsification Rate (FR)** | **{base.get('falsification_rate', 0):.2%}** | **{ft.get('falsification_rate', 0):.2%}** | **{lift:+.2%}** | **`>= +15.00%` lift** | **{pass_lift}** |
| Harness Error Rate | {base.get('harness_error_rate', 0):.2%} | {ft_harness:.2%} | {(ft_harness - base.get('harness_error_rate', 0)):+.2%} | `< 5.00%` | **{pass_harness}** |
{h2h_section}
![Skeptic Comparison](charts/skeptic_comparison.png)
"""
    Path(args.report_out).write_text(md, encoding="utf-8")
    print(f"Wrote report to {args.report_out}")


if __name__ == "__main__":
    main()
