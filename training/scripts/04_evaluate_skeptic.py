"""Stage 4: Evaluate fine-tuned QLoRA Skeptic vs. zero-shot baseline in SandboxRunner."""

from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List

from train_utils import (
    BASE_MODEL_ID,
    OUTPUT_DIR,
    PROCESSED_DIR,
    ensure_dirs,
    load_jsonl,
    read_json,
    write_json,
)

baseline_mod = import_module("02_baseline_eval")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned Skeptic against baseline.")
    parser.add_argument("--val", default=str(PROCESSED_DIR / "val_sft.jsonl"))
    parser.add_argument("--adapter-dir", default=str(OUTPUT_DIR / "checkpoints" / "skeptic_qlora"))
    parser.add_argument("--baseline-metrics", default=str(OUTPUT_DIR / "baseline_metrics.json"))
    parser.add_argument("--out", default=str(OUTPUT_DIR / "skeptic_eval_results.json"))
    parser.add_argument("--model-id", default=BASE_MODEL_ID)
    parser.add_argument("--max-samples", type=int, default=0, help="Cap eval rows on GPU (0 = all).")
    parser.add_argument("--batch-size", type=int, default=8, help="GPU decoding batch size.")
    parser.add_argument("--dry-run", action="store_true", help="Run SandboxRunner on sample predictions.")
    return parser.parse_args()


def _generate_with_adapter(
    rows: List[Dict[str, Any]],
    model_id: str,
    adapter_dir: str,
    batch_size: int = 8,
) -> List[str]:
    if not rows:
        return []

    import torch
    from peft import PeftModel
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
    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base_model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()

    step = max(1, batch_size)
    batches = [rows[i : i + step] for i in range(0, len(rows), step)]
    try:
        from tqdm.auto import tqdm
        iterator = tqdm(batches, desc=f"Fine-tuned Skeptic eval (bs={step})")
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


def main() -> None:
    args = parse_args()
    ensure_dirs()

    baseline = read_json(Path(args.baseline_metrics)) if Path(args.baseline_metrics).exists() else {}
    val_rows = load_jsonl(Path(args.val))
    effective_cap = args.max_samples
    if (
        effective_cap == 0
        and not args.dry_run
        and baseline.get("mode") == "colab_gpu_zero_shot"
        and int(baseline.get("total_eval", 0)) > 0
    ):
        effective_cap = int(baseline["total_eval"])
        print(f"Aligning eval slice with baseline total_eval={effective_cap} rows.")
    if effective_cap and effective_cap > 0:
        val_rows = val_rows[:effective_cap]
    if args.dry_run:
        preds = [r["minimal_counter_example"] for r in val_rows]
        mode = "dry_run_mock"
    else:
        preds = _generate_with_adapter(
            val_rows,
            args.model_id,
            args.adapter_dir,
            batch_size=args.batch_size,
        )
        mode = "colab_gpu_qlora_eval"

    ft_metrics = baseline_mod.evaluate_predictions(val_rows, preds)
    ft_metrics["mode"] = mode

    base_fr = float(baseline.get("falsification_rate", 0.0))
    ft_fr = float(ft_metrics["falsification_rate"])

    payload = {
        "mode": mode,
        "baseline": baseline,
        "fine_tuned": ft_metrics,
        "falsification_lift": round(ft_fr - base_fr, 4),
    }
    write_json(Path(args.out), payload)
    print(f"Eval ({mode}): Fine-Tuned FR={ft_fr:.2%} vs Baseline FR={base_fr:.2%} (lift={payload['falsification_lift']:+.2%})")


if __name__ == "__main__":
    main()
