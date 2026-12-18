"""Stage 2: Measure zero-shot Qwen2.5-Coder-7B Skeptic baseline on val_sft.jsonl."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
from typing import Any, Dict, List

from train_utils import (
    BASE_MODEL_ID,
    OUTPUT_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    load_jsonl,
    write_json,
    write_jsonl,
)

from adv_core.sandbox import SandboxRunner, extract_python_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate zero-shot Skeptic baseline.")
    parser.add_argument("--val", default=str(PROCESSED_DIR / "val_sft.jsonl"))
    parser.add_argument("--out", default=str(OUTPUT_DIR / "baseline_metrics.json"))
    parser.add_argument(
        "--predictions-out",
        default=str(OUTPUT_DIR / "baseline_predictions.jsonl"),
        help="Path to save per-row predictions and sandbox outcomes.",
    )
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--max-samples", type=int, default=0, help="Cap eval rows on GPU (0 = all).")
    parser.add_argument("--dry-run", action="store_true", help="Mock model inference locally (CPU-safe).")
    return parser.parse_args()


def _mock_zero_shot_prediction(row: Dict[str, Any], index: int) -> str:
    """Deterministic weak baseline mock: fails on half the samples to simulate zero-shot gaps."""
    if index % 2 == 0:
        return row["minimal_counter_example"]
    return "assert True  # zero-shot model agreed sycophantically"


def evaluate_predictions_detailed(
    rows: List[Dict[str, Any]], preds: List[str]
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate predictions in SandboxRunner and return aggregate metrics + per-row records."""
    total = len(rows)
    syntax_valid = 0
    falsified = 0
    harness_errors = 0
    records: List[Dict[str, Any]] = []

    for row, pred in zip(rows, preds):
        clean_pred = extract_python_code(pred)
        outcome = "syntax_error"
        error_type = "SyntaxError"
        error_message = "Empty or unparseable prediction"

        if clean_pred:
            try:
                ast.parse(clean_pred)
                syntax_valid += 1
                res = SandboxRunner.execute(row["flawed_solution"], test_code=clean_pred, timeout_seconds=2.0)
                if not res.passed:
                    if res.error_type in ("TypeError", "NameError", "SyntaxError"):
                        harness_errors += 1
                        outcome = "harness_error"
                    else:
                        falsified += 1
                        outcome = "falsified"
                    error_type = res.error_type or "UnknownError"
                    error_message = (res.stderr or "").strip().splitlines()[-1] if res.stderr else ""
                else:
                    outcome = "missed"
                    error_type = ""
                    error_message = ""
            except SyntaxError as exc:
                error_type = "SyntaxError"
                error_message = str(exc)

        records.append(
            {
                "triple_id": row.get("triple_id", ""),
                "base_task_id": row.get("base_task_id", ""),
                "mutation_type": row.get("mutation_type", ""),
                "outcome": outcome,
                "error_type": error_type,
                "error_message": error_message,
                "prediction": clean_pred,
                "ground_truth": row.get("minimal_counter_example", ""),
            }
        )

    metrics = {
        "total_eval": total,
        "syntax_valid_rate": round(syntax_valid / total, 4) if total else 0.0,
        "falsification_rate": round(falsified / total, 4) if total else 0.0,
        "harness_error_rate": round(harness_errors / total, 4) if total else 0.0,
    }
    return metrics, records


def evaluate_predictions(rows: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    metrics, _ = evaluate_predictions_detailed(rows, preds)
    return metrics


def _generate_with_gpu(rows: List[Dict[str, Any]], model_id: str) -> List[str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Per AGENTS.md, never run 7B inference locally. "
            "Run on Google Colab T4 or pass --dry-run."
        )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")

    try:
        from tqdm.auto import tqdm
        iterator = tqdm(rows, desc="Zero-shot Skeptic eval")
    except ImportError:
        iterator = rows

    preds: List[str] = []
    for row in iterator:
        prompt_msgs = [m for m in row["messages"] if m["role"] != "assistant"]
        text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=192, do_sample=False)
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        preds.append(gen)
    return preds


def main() -> None:
    args = parse_args()
    ensure_dirs()

    val_rows = load_jsonl(Path(args.val))
    if args.max_samples and args.max_samples > 0:
        val_rows = val_rows[: args.max_samples]
    if args.dry_run:
        preds = [_mock_zero_shot_prediction(r, i) for i, r in enumerate(val_rows)]
        mode = "dry_run_mock"
    else:
        preds = _generate_with_gpu(val_rows, args.model_id)
        mode = "colab_gpu_zero_shot"

    metrics, pred_records = evaluate_predictions_detailed(val_rows, preds)
    metrics["mode"] = mode
    metrics["model_id"] = args.model_id
    write_json(Path(args.out), metrics)
    write_jsonl(Path(args.predictions_out), pred_records)
    print(f"Baseline ({mode}): FR={metrics['falsification_rate']:.2%}, Syntax={metrics['syntax_valid_rate']:.2%}")


if __name__ == "__main__":
    main()
