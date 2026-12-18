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
    parser.add_argument("--batch-size", type=int, default=8, help="GPU decoding batch size.")
    parser.add_argument(
        "--resume-from",
        default="",
        help="Optional path to existing baseline_predictions.jsonl to reuse by triple_id without duplication.",
    )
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

    metrics = _summarize_records(records)
    return metrics, records


def _summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(records)
    syntax_valid = sum(1 for r in records if r.get("outcome") != "syntax_error")
    falsified = sum(1 for r in records if r.get("outcome") == "falsified")
    harness_errors = sum(1 for r in records if r.get("outcome") == "harness_error")
    return {
        "total_eval": total,
        "syntax_valid_rate": round(syntax_valid / total, 4) if total else 0.0,
        "falsification_rate": round(falsified / total, 4) if total else 0.0,
        "harness_error_rate": round(harness_errors / total, 4) if total else 0.0,
    }


def evaluate_predictions(rows: List[Dict[str, Any]], preds: List[str]) -> Dict[str, Any]:
    metrics, _ = evaluate_predictions_detailed(rows, preds)
    return metrics


def _generate_with_gpu(
    rows: List[Dict[str, Any]],
    model_id: str,
    batch_size: int = 8,
) -> List[str]:
    if not rows:
        return []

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
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
    model.eval()

    step = max(1, batch_size)
    batches = [rows[i : i + step] for i in range(0, len(rows), step)]
    try:
        from tqdm.auto import tqdm
        iterator = tqdm(batches, desc=f"Zero-shot Skeptic eval (bs={step})")
    except ImportError:
        iterator = batches

    preds: List[str] = []
    for batch in iterator:
        texts = [
            tokenizer.apply_chat_template(
                [m for m in r["messages"] if m["role"] != "assistant"],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        for seq in out:
            gen = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            preds.append(gen)
    return preds


def _load_resume_cache(
    resume_path: Path,
    valid_ids: set[str],
    allow_mock: bool,
) -> Dict[str, Dict[str, Any]]:
    cached: Dict[str, Dict[str, Any]] = {}
    if not resume_path.exists():
        return cached
    for rec in load_jsonl(resume_path):
        tid = rec.get("triple_id", "")
        if not tid or tid not in valid_ids:
            continue
        if not allow_mock and "# zero-shot model agreed sycophantically" in str(rec.get("prediction", "")):
            continue
        cached[tid] = rec
    return cached


def main() -> None:
    args = parse_args()
    ensure_dirs()

    val_rows = load_jsonl(Path(args.val))
    if args.max_samples and args.max_samples > 0:
        val_rows = val_rows[: args.max_samples]

    valid_ids = {r.get("triple_id", "") for r in val_rows if r.get("triple_id", "")}
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if args.resume_from:
        cached_by_id = _load_resume_cache(
            Path(args.resume_from),
            valid_ids=valid_ids,
            allow_mock=args.dry_run,
        )

    pending_pairs = [
        (idx, r) for idx, r in enumerate(val_rows) if r.get("triple_id", "") not in cached_by_id
    ]
    pending_rows = [r for _, r in pending_pairs]

    if cached_by_id:
        print(
            f"Resume ({args.resume_from}): reusing {len(cached_by_id)} cached rows, "
            f"evaluating {len(pending_rows)} remaining rows..."
        )

    if args.dry_run:
        pending_preds = [_mock_zero_shot_prediction(r, idx) for idx, r in pending_pairs]
        mode = "dry_run_mock"
    else:
        pending_preds = _generate_with_gpu(pending_rows, args.model_id, batch_size=args.batch_size)
        mode = "colab_gpu_zero_shot"

    _, new_records = evaluate_predictions_detailed(pending_rows, pending_preds)
    new_by_id = {r["triple_id"]: r for r in new_records if r.get("triple_id")}

    # Reassemble in exact val_rows order with strict zero-duplication check
    pred_records: List[Dict[str, Any]] = []
    new_iter = iter(new_records)
    for row in val_rows:
        tid = row.get("triple_id", "")
        if tid and tid in cached_by_id:
            pred_records.append(cached_by_id[tid])
        elif tid and tid in new_by_id:
            pred_records.append(new_by_id[tid])
        else:
            pred_records.append(next(new_iter))

    assert len(pred_records) == len(val_rows), "Row count mismatch after resume merge!"
    if len(valid_ids) == len(val_rows):
        merged_ids = {r["triple_id"] for r in pred_records}
        assert len(merged_ids) == len(val_rows), "Duplicate triple_id detected after resume merge!"

    metrics = _summarize_records(pred_records)
    metrics["mode"] = mode
    metrics["model_id"] = args.model_id
    write_json(Path(args.out), metrics)
    write_jsonl(Path(args.predictions_out), pred_records)
    print(f"Baseline ({mode}): FR={metrics['falsification_rate']:.2%}, Syntax={metrics['syntax_valid_rate']:.2%}")


if __name__ == "__main__":
    main()
