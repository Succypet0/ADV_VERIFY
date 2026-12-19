"""Stage 4: Evaluate fine-tuned QLoRA Skeptic vs. zero-shot baseline in SandboxRunner."""

from __future__ import annotations

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Dict, List

from train_utils import (
    BASE_MODEL_ID,
    OUTPUT_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    load_jsonl,
    read_json,
    write_json,
    write_jsonl,
)

baseline_mod = import_module("02_baseline_eval")

DEFAULT_BASELINE_PREDS = OUTPUT_DIR / "baseline_predictions.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Skeptic against baseline.")
    parser.add_argument("--val", default=str(PROCESSED_DIR / "val_sft.jsonl"))
    parser.add_argument("--adapter-dir", default=str(OUTPUT_DIR / "checkpoints" / "skeptic_qlora"))
    parser.add_argument("--baseline-metrics", default=str(OUTPUT_DIR / "baseline_metrics.json"))
    parser.add_argument(
        "--baseline-predictions",
        default="",
        help="Optional path to baseline_predictions.jsonl to lock onto baseline triple_ids.",
    )
    parser.add_argument("--out", default=str(OUTPUT_DIR / "skeptic_eval_results.json"))
    parser.add_argument(
        "--predictions-out",
        default=str(OUTPUT_DIR / "finetuned_predictions.jsonl"),
        help="Path to save per-row fine-tuned predictions and sandbox outcomes.",
    )
    parser.add_argument(
        "--resume-from",
        default="",
        help="Optional path to existing finetuned_predictions.jsonl to reuse by triple_id without duplication.",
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
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--max-samples", type=int, default=0, help="Cap eval rows on GPU (0 = align with baseline).")
    parser.add_argument(
        "--eval-all",
        action="store_true",
        help="Evaluate ALL rows in val_sft.jsonl even if baseline_predictions has fewer rows.",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="GPU decoding batch size.")
    parser.add_argument("--dry-run", action="store_true", help="Run SandboxRunner on sample predictions.")
    return parser.parse_args()


def _load_resume_cache(
    resume_path: Path,
    valid_ids: set[str],
) -> Dict[str, Dict[str, Any]]:
    cached: Dict[str, Dict[str, Any]] = {}
    if not resume_path.exists():
        return cached
    for rec in load_jsonl(resume_path):
        tid = rec.get("triple_id", "")
        if tid and tid in valid_ids:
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


def align_val_rows_to_baseline(
    val_rows: List[Dict[str, Any]],
    baseline_metrics: Dict[str, Any],
    baseline_preds_path: Path | None,
    explicit_baseline_preds: bool,
    max_samples: int,
    dry_run: bool,
    eval_all: bool = False,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    """Align evaluation rows 1-to-1 with baseline_predictions.jsonl triple_ids when available."""
    base_records: List[Dict[str, Any]] = []
    aligned_by_id = False

    if baseline_preds_path and baseline_preds_path.exists():
        candidate_base = load_jsonl(baseline_preds_path)
        base_ids = [r.get("triple_id", "") for r in candidate_base if r.get("triple_id", "")]
        val_by_id = {r.get("triple_id", ""): r for r in val_rows if r.get("triple_id", "")}
        missing = [tid for tid in base_ids if tid not in val_by_id]

        if eval_all:
            base_records = candidate_base
            aligned_by_id = bool(base_ids and len(base_ids) == len(val_rows) and not missing)
            print(f"Full eval mode: evaluating ALL {len(val_rows)} val_sft rows (paired baseline rows={len(base_records)}).")
        elif base_ids and not missing:
            val_rows = [val_by_id[tid] for tid in base_ids]
            assert [r["triple_id"] for r in val_rows] == base_ids, "Baseline triple_id ordering mismatch!"
            base_records = candidate_base
            aligned_by_id = True
            print(f"Locked evaluation onto exact {len(val_rows)}/{len(base_ids)} baseline triple_ids.")
        elif explicit_baseline_preds or not dry_run:
            raise ValueError(
                f"Baseline predictions file {baseline_preds_path} contains {len(missing)} triple_id(s) "
                f"not found in {len(val_rows)} val_sft rows (first missing: {missing[:3]})."
            )

    if max_samples and max_samples > 0:
        val_rows = val_rows[:max_samples]
        if base_records:
            keep_ids = {r.get("triple_id", "") for r in val_rows}
            base_records = [r for r in base_records if r.get("triple_id", "") in keep_ids]
    elif (
        not eval_all
        and not aligned_by_id
        and not dry_run
        and baseline_metrics.get("mode") == "colab_gpu_zero_shot"
        and int(baseline_metrics.get("total_eval", 0)) > 0
    ):
        effective_cap = int(baseline_metrics["total_eval"])
        print(f"Aligning eval slice count with baseline total_eval={effective_cap} rows.")
        val_rows = val_rows[:effective_cap]

    return val_rows, base_records, aligned_by_id


def compute_head_to_head(
    base_records: List[Dict[str, Any]],
    ft_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare baseline vs. fine-tuned outcomes row-by-row on shared triple_ids."""
    base_by_id = {r["triple_id"]: r for r in base_records if r.get("triple_id")}
    newly_caught_ids: List[str] = []
    regression_ids: List[str] = []
    retained = 0
    still_missed = 0

    op_tot: Counter[str] = Counter()
    op_base: Counter[str] = Counter()
    op_ft: Counter[str] = Counter()

    paired = 0
    for ft_rec in ft_records:
        tid = ft_rec.get("triple_id", "")
        if not tid or tid not in base_by_id:
            continue
        base_rec = base_by_id[tid]
        paired += 1

        b_ok = base_rec.get("outcome") == "falsified"
        f_ok = ft_rec.get("outcome") == "falsified"

        if not b_ok and f_ok:
            newly_caught_ids.append(tid)
        elif b_ok and not f_ok:
            regression_ids.append(tid)
        elif b_ok and f_ok:
            retained += 1
        else:
            still_missed += 1

        op = (ft_rec.get("mutation_type") or base_rec.get("mutation_type") or "unknown").split("@", 1)[0]
        op_tot[op] += 1
        if b_ok:
            op_base[op] += 1
        if f_ok:
            op_ft[op] += 1

    per_op: Dict[str, Dict[str, Any]] = {}
    for op, tot in op_tot.most_common():
        b_fr = round(op_base[op] / tot, 4) if tot else 0.0
        f_fr = round(op_ft[op] / tot, 4) if tot else 0.0
        per_op[op] = {
            "total": tot,
            "baseline_caught": op_base[op],
            "finetuned_caught": op_ft[op],
            "baseline_fr": b_fr,
            "finetuned_fr": f_fr,
            "lift": round(f_fr - b_fr, 4),
        }

    return {
        "paired_rows": paired,
        "bugs_newly_caught": len(newly_caught_ids),
        "regressions": len(regression_ids),
        "retained_catches": retained,
        "still_missed": still_missed,
        "newly_caught_sample_ids": newly_caught_ids[:20],
        "regression_sample_ids": regression_ids[:20],
        "per_operator_falsification_rate": per_op,
    }


def _generate_with_adapter(
    rows: List[Dict[str, Any]],
    model_id: str,
    adapter_dir: str,
    batch_size: int = 8,
    on_batch_done: Callable[[List[Dict[str, Any]], List[str]], None] | None = None,
) -> List[str]:
    if not rows:
        return []

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Per AGENTS.md, never run 7B inference locally. "
            "Run on Google Colab GPU or pass --dry-run."
        )

    torch.cuda.empty_cache()
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"[Fine-Tuned GPU] {torch.cuda.get_device_name(0)} -> dtype={compute_dtype}, batch_size={batch_size}")

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tok_src = adapter_dir if (Path(adapter_dir) / "tokenizer_config.json").exists() else model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb,
        device_map={"": 0},
        **baseline_mod._model_dtype_kwarg(compute_dtype),
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    step = max(1, batch_size)
    batches = [rows[i : i + step] for i in range(0, len(rows), step)]
    try:
        from tqdm.auto import tqdm
        iterator = tqdm(batches, desc=f"Fine-tuned Skeptic eval (bs={step})")
    except ImportError:
        iterator = batches

    def _generate_batch_safe(sub_batch: List[Dict[str, Any]]) -> List[str]:
        texts = [
            tokenizer.apply_chat_template(
                [m for m in r["messages"] if m["role"] != "assistant"],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in sub_batch
        ]
        try:
            inputs = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=192,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            return [
                tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                for seq in out
            ]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(sub_batch) == 1:
                raise
            mid = len(sub_batch) // 2
            print(f"  [OOM Recovery] Splitting batch of {len(sub_batch)} -> {mid} + {len(sub_batch) - mid}")
            return _generate_batch_safe(sub_batch[:mid]) + _generate_batch_safe(sub_batch[mid:])

    preds: List[str] = []
    for batch in iterator:
        batch_preds = _generate_batch_safe(batch)
        preds.extend(batch_preds)
        if on_batch_done is not None:
            on_batch_done(batch, batch_preds)
    return preds


def main() -> None:
    args = parse_args()
    ensure_dirs()

    baseline = read_json(Path(args.baseline_metrics)) if Path(args.baseline_metrics).exists() else {}
    raw_val_rows = load_jsonl(Path(args.val))

    explicit_base_preds = bool(args.baseline_predictions)
    base_preds_path = Path(args.baseline_predictions) if explicit_base_preds else DEFAULT_BASELINE_PREDS

    val_rows, base_records, aligned_by_id = align_val_rows_to_baseline(
        val_rows=raw_val_rows,
        baseline_metrics=baseline,
        baseline_preds_path=base_preds_path if base_preds_path.exists() else None,
        explicit_baseline_preds=explicit_base_preds,
        max_samples=args.max_samples,
        dry_run=args.dry_run,
        eval_all=args.eval_all,
    )

    valid_ids = {r.get("triple_id", "") for r in val_rows if r.get("triple_id", "")}
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if args.resume_from:
        cached_by_id = _load_resume_cache(Path(args.resume_from), valid_ids=valid_ids)

    pending_rows = [r for r in val_rows if r.get("triple_id", "") not in cached_by_id]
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
        recs = [baseline_mod.evaluate_single_prediction(r, p) for r, p in zip(batch_rows, batch_preds)]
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
        pending_preds = [r["minimal_counter_example"] for r in pending_rows]
        _, new_records = baseline_mod.evaluate_predictions_detailed(pending_rows, pending_preds)
        mode = "dry_run_mock"
    else:
        _generate_with_adapter(
            pending_rows,
            args.model_id,
            args.adapter_dir,
            batch_size=args.batch_size,
            on_batch_done=_on_batch_done,
        )
        mode = "colab_gpu_qlora_eval"

    if ckpt_path is not None and buffered_records:
        _append_and_flush_records(ckpt_path, ckpt_state, buffered_records)
        buffered_records.clear()

    new_by_id = {r["triple_id"]: r for r in new_records if r.get("triple_id")}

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

    assert len(pred_records) == len(val_rows), "Row count mismatch after fine-tuned resume merge!"
    if len(valid_ids) == len(val_rows):
        merged_ids = {r["triple_id"] for r in pred_records}
        assert len(merged_ids) == len(val_rows), "Duplicate triple_id detected after fine-tuned resume merge!"

    ft_metrics = baseline_mod._summarize_records(pred_records)
    ft_metrics["mode"] = mode

    if base_records and (aligned_by_id or len(base_records) == len(val_rows)):
        effective_baseline = baseline_mod._summarize_records(base_records)
        effective_baseline["mode"] = baseline.get("mode", mode)
        effective_baseline["model_id"] = baseline.get("model_id", args.model_id)
    else:
        effective_baseline = baseline

    base_fr = float(effective_baseline.get("falsification_rate", 0.0))
    ft_fr = float(ft_metrics["falsification_rate"])

    payload: Dict[str, Any] = {
        "mode": mode,
        "aligned_to_baseline_ids": aligned_by_id,
        "baseline": effective_baseline,
        "fine_tuned": ft_metrics,
        "falsification_lift": round(ft_fr - base_fr, 4),
    }
    if base_records:
        payload["head_to_head"] = compute_head_to_head(base_records, pred_records)

    write_json(Path(args.out), payload)
    write_jsonl(Path(args.predictions_out), pred_records)
    if ckpt_path is not None:
        write_jsonl(ckpt_path, pred_records)
    print(
        f"Eval ({mode}): Fine-Tuned FR={ft_fr:.2%} vs Baseline FR={base_fr:.2%} "
        f"(lift={payload['falsification_lift']:+.2%}, rows={ft_metrics['total_eval']})"
    )


if __name__ == "__main__":
    main()
