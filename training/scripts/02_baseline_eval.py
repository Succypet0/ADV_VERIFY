"""Stage 2: Measure zero-shot Qwen2.5-Coder-7B Skeptic baseline on val_sft.jsonl."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List

from train_utils import (
    BASE_MODEL_ID,
    OUTPUT_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    load_jsonl,
    write_json,
    write_jsonl,
)

from adv_core.models import SandboxResult
from adv_core.sandbox import SandboxRunner, extract_python_code

_SAFE_Z3_MODULES = {"z3", "math", "fractions", "itertools", "functools", "typing"}
_DISALLOWED_Z3_CALLS = {"eval", "exec", "open", "__import__", "compile", "input", "breakpoint"}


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
    parser.add_argument(
        "--checkpoint-path",
        default="",
        help="Optional JSONL path to flush progress incrementally during GPU eval.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=64,
        help="Flush completed records to --checkpoint-path every N rows (default 64).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Mock model inference locally (CPU-safe).")
    return parser.parse_args()


def _mock_zero_shot_prediction(row: Dict[str, Any], index: int) -> str:
    """Deterministic weak baseline mock: fails on half the samples to simulate zero-shot gaps."""
    if index % 2 == 0:
        return row["minimal_counter_example"]
    return "assert True  # zero-shot model agreed sycophantically"


def _is_safe_z3_contract_test(code: str) -> bool:
    """Return True iff code uses z3 cleanly with zero disallowed imports, calls, or dunders."""
    if "z3" not in code:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False

    uses_z3 = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _SAFE_Z3_MODULES:
                    return False
                if root == "z3":
                    uses_z3 = True
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _SAFE_Z3_MODULES:
                return False
            if root == "z3":
                uses_z3 = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _DISALLOWED_Z3_CALLS:
                return False
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr.endswith("__"):
            return False
    return uses_z3


def _execute_safe_z3_test(flawed_solution: str, test_code: str, timeout_seconds: float = 2.0) -> SandboxResult:
    """Run an AST-checked Z3 contract test in an isolated subprocess with a hard timeout."""
    source = f"{flawed_solution}\n\n{test_code}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tmp:
        tmp.write(source)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
        )
        out_str = proc.stdout or ""
        err_str = proc.stderr or ""
        if proc.returncode == 0:
            return SandboxResult(passed=True, stdout=out_str, stderr=err_str, exit_code=0, error_type="")
        stderr = err_str.strip()
        last_line = stderr.splitlines()[-1] if stderr else ""
        if "AssertionError" in last_line or "AssertionError" in stderr:
            err_type = "RuntimeOrAssertionError"
        elif "TypeError" in last_line:
            err_type = "TypeError"
        elif "NameError" in last_line:
            err_type = "NameError"
        elif "SyntaxError" in last_line:
            err_type = "SyntaxError"
        else:
            err_type = "RuntimeOrAssertionError"
        return SandboxResult(passed=False, stdout=out_str, stderr=err_str, exit_code=int(proc.returncode), error_type=err_type)
    except subprocess.TimeoutExpired:
        return SandboxResult(
            passed=False,
            stdout="",
            stderr=f"TimeoutExpired after {timeout_seconds}s",
            exit_code=-1,
            error_type="TimeoutExpired",
            timed_out=True,
        )
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def evaluate_single_prediction(row: Dict[str, Any], pred: str) -> Dict[str, Any]:
    """Evaluate one prediction in SandboxRunner (or safe Z3 subprocess) and return its record."""
    clean_pred = extract_python_code(pred)
    outcome = "syntax_error"
    error_type = "SyntaxError"
    error_message = "Empty or unparseable prediction"

    if clean_pred:
        try:
            ast.parse(clean_pred)
            if _is_safe_z3_contract_test(clean_pred):
                res = _execute_safe_z3_test(row["flawed_solution"], clean_pred, timeout_seconds=2.0)
            else:
                res = SandboxRunner.execute(row["flawed_solution"], test_code=clean_pred, timeout_seconds=2.0)

            if not res.passed:
                if res.error_type in ("TypeError", "NameError", "SyntaxError", "SecurityViolation"):
                    outcome = "harness_error"
                else:
                    outcome = "falsified"
                error_type = res.error_type or "UnknownError"
                error_message = (res.stderr or "").strip().splitlines()[-1] if res.stderr else ""
            else:
                outcome = "missed"
                error_type = ""
                error_message = ""
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            outcome = "syntax_error"
            error_type = "SyntaxError"
            error_message = str(exc)[:240]
        except Exception as exc:
            outcome = "harness_error"
            error_type = type(exc).__name__
            error_message = str(exc)[:240]

    return {
        "triple_id": row.get("triple_id", ""),
        "base_task_id": row.get("base_task_id", ""),
        "mutation_type": row.get("mutation_type", ""),
        "outcome": outcome,
        "error_type": error_type,
        "error_message": error_message,
        "prediction": clean_pred,
        "ground_truth": row.get("minimal_counter_example", ""),
    }


def evaluate_predictions_detailed(
    rows: List[Dict[str, Any]], preds: List[str]
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate predictions in SandboxRunner and return aggregate metrics + per-row records."""
    records = [evaluate_single_prediction(row, pred) for row, pred in zip(rows, preds)]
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


def _model_dtype_kwarg(compute_dtype: Any) -> Dict[str, Any]:
    """Use dtype= on transformers>=4.56 to avoid torch_dtype deprecation notice."""
    try:
        import transformers
        parts = [int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit()]
        if tuple(parts) >= (4, 56):
            return {"dtype": compute_dtype}
    except Exception:
        pass
    return {"torch_dtype": compute_dtype}


def _generate_with_gpu(
    rows: List[Dict[str, Any]],
    model_id: str,
    batch_size: int = 8,
    on_batch_done: Callable[[List[Dict[str, Any]], List[str]], None] | None = None,
) -> List[str]:
    if not rows:
        return []

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Per AGENTS.md, never run 7B inference locally. "
            "Run on Google Colab GPU or pass --dry-run."
        )

    torch.cuda.empty_cache()
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Zero-Shot GPU] {torch.cuda.get_device_name(0)} -> dtype={compute_dtype}, batch_size={batch_size}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map={"": 0},
        **_model_dtype_kwarg(compute_dtype),
    )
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
        batch_preds = [
            tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
            for seq in out
        ]
        preds.extend(batch_preds)
        if on_batch_done is not None:
            on_batch_done(batch, batch_preds)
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


def _append_and_flush_records(
    ckpt_path: Path,
    existing_by_id: Dict[str, Dict[str, Any]],
    new_records: List[Dict[str, Any]],
) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    for rec in new_records:
        tid = rec.get("triple_id", "")
        if tid:
            existing_by_id[tid] = rec
    write_jsonl(ckpt_path, list(existing_by_id.values()))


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

    ckpt_path = Path(args.checkpoint_path) if args.checkpoint_path else None
    flush_every = max(1, args.flush_every)
    buffered_records: List[Dict[str, Any]] = []
    ckpt_state: Dict[str, Dict[str, Any]] = dict(cached_by_id)
    new_records: List[Dict[str, Any]] = []

    def _on_batch_done(batch_rows: List[Dict[str, Any]], batch_preds: List[str]) -> None:
        recs = [evaluate_single_prediction(r, p) for r, p in zip(batch_rows, batch_preds)]
        new_records.extend(recs)
        if ckpt_path is not None:
            buffered_records.extend(recs)
            if len(buffered_records) >= flush_every:
                try:
                    _append_and_flush_records(ckpt_path, ckpt_state, buffered_records)
                    print(f"  [Checkpoint] Flushed {len(ckpt_state)}/{len(val_rows)} rows to {ckpt_path}")
                    buffered_records.clear()
                except OSError as exc:
                    print(f"  [Checkpoint Warning] Transient Drive flush skipped (will retry next batch): {exc}")

    if args.dry_run:
        pending_preds = [_mock_zero_shot_prediction(r, idx) for idx, r in pending_pairs]
        _, new_records = evaluate_predictions_detailed(pending_rows, pending_preds)
        mode = "dry_run_mock"
    else:
        _generate_with_gpu(
            pending_rows,
            args.model_id,
            batch_size=args.batch_size,
            on_batch_done=_on_batch_done,
        )
        mode = "colab_gpu_zero_shot"

    if ckpt_path is not None and buffered_records:
        _append_and_flush_records(ckpt_path, ckpt_state, buffered_records)
        buffered_records.clear()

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
    if ckpt_path is not None:
        write_jsonl(ckpt_path, pred_records)
    print(f"Baseline ({mode}): FR={metrics['falsification_rate']:.2%}, Syntax={metrics['syntax_valid_rate']:.2%}, rows={metrics['total_eval']}")


if __name__ == "__main__":
    main()
