"""Stage 3: Hardware-adaptive 4-bit QLoRA SFTTrainer for Qwen2.5-Coder-7B Skeptic (Colab L4/A100/T4)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

from train_utils import (
    OUTPUT_DIR,
    PROCESSED_DIR,
    QLoRAConfigSpec,
    ensure_dirs,
    read_json,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-Coder-7B Skeptic with 4-bit QLoRA.")
    parser.add_argument("--train", default=str(PROCESSED_DIR / "train_sft.jsonl"))
    parser.add_argument("--val", default=str(PROCESSED_DIR / "val_sft.jsonl"))
    parser.add_argument("--adapter-dir", default=str(OUTPUT_DIR / "checkpoints" / "skeptic_qlora"))
    parser.add_argument("--metrics-out", default=str(OUTPUT_DIR / "train_metrics.json"))
    parser.add_argument("--config", default="", help="Optional JSON file matching QLoRAConfigSpec.")
    parser.add_argument("--base-model", default=None, help="Override base_model_id.")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning_rate.")
    parser.add_argument("--max-seq-length", type=int, default=None, help="Override max_seq_length.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per_device_train_batch_size.")
    parser.add_argument("--grad-accum", type=int, default=None, help="Override gradient_accumulation_steps.")
    parser.add_argument("--epochs", type=int, default=None, help="Override num_train_epochs (default 2).")
    parser.add_argument("--eval-steps", type=int, default=None, help="Override mid-training eval_steps.")
    parser.add_argument("--eval-samples", type=int, default=None, help="Override mid-training eval_samples (0 = all).")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional max optimizer steps (-1 = full epochs).")
    parser.add_argument("--no-resume", action="store_true", help="Disable automatic checkpoint-* resumption.")
    parser.add_argument("--no-auto-hardware", action="store_true", help="Disable L4/A100/T4 auto micro-batch/bf16 tuning.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without loading 7B weights.")
    return parser.parse_args()


def resolve_gpu_profile(
    spec: QLoRAConfigSpec,
    gpu_name: str,
    vram_gb: float,
    bf16_supported: bool,
    explicit_batch_override: bool = False,
    no_auto_hardware: bool = False,
) -> Dict[str, Any]:
    """Select optimal precision and micro-batch packing while preserving effective batch size."""
    auto_hw = bool(spec.auto_hardware) and not no_auto_hardware
    use_bf16 = bool(bf16_supported) if auto_hw else False
    use_fp16 = (not use_bf16) if auto_hw else bool(spec.fp16)

    train_bs = spec.per_device_train_batch_size
    grad_accum = spec.gradient_accumulation_steps
    eval_bs = spec.per_device_eval_batch_size
    target_eff_bs = max(1, train_bs * grad_accum)

    if auto_hw and not explicit_batch_override and target_eff_bs == 8:
        if vram_gb >= 36.0:
            train_bs, grad_accum, eval_bs = 4, 2, 4
        elif vram_gb >= 21.0:
            train_bs, grad_accum, eval_bs = 2, 4, 4
        else:
            train_bs, grad_accum, eval_bs = 1, 8, 2

    return {
        "gpu_name": gpu_name,
        "gpu_vram_gb": round(vram_gb, 2),
        "compute_dtype": "bfloat16" if use_bf16 else "float16",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "per_device_train_batch_size": train_bs,
        "gradient_accumulation_steps": grad_accum,
        "per_device_eval_batch_size": eval_bs,
        "effective_batch_size": train_bs * grad_accum,
    }


def _train_on_colab_gpu(args: argparse.Namespace, spec: QLoRAConfigSpec) -> dict:
    import inspect
    import torch
    import trl
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Per AGENTS.md, never run QLoRA training locally. "
            "Execute this script on Google Colab GPU or pass --dry-run."
        )

    t0 = time.perf_counter()
    torch.cuda.empty_cache()

    gpu_props = torch.cuda.get_device_properties(0)
    vram_gb = gpu_props.total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    explicit_batch = args.batch_size is not None or args.grad_accum is not None

    profile = resolve_gpu_profile(
        spec,
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        bf16_supported=bf16_ok,
        explicit_batch_override=explicit_batch,
        no_auto_hardware=args.no_auto_hardware,
    )
    compute_dtype = torch.bfloat16 if profile["bf16"] else torch.float16
    print(
        f"[GPU Profile] {profile['gpu_name']} ({profile['gpu_vram_gb']} GB) -> "
        f"dtype={profile['compute_dtype']}, bs={profile['per_device_train_batch_size']}, "
        f"grad_accum={profile['gradient_accumulation_steps']} (effective_bs={profile['effective_batch_size']})"
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        spec.base_model_id,
        quantization_config=bnb_config,
        torch_dtype=compute_dtype,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_config = LoraConfig(
        r=spec.lora_r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        target_modules=spec.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files={"train": args.train, "validation": args.val})
    raw_cols = list(dataset["train"].column_names)

    def _format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    dataset = dataset.map(_format_chat, remove_columns=raw_cols)
    val_ds = dataset["validation"]
    if spec.eval_samples and spec.eval_samples > 0 and len(val_ds) > spec.eval_samples:
        val_ds = val_ds.select(range(spec.eval_samples))
        print(f"Bounded mid-training validation loss slice to {len(val_ds)} rows (eval_steps={spec.eval_steps}).")

    ArgsCls = getattr(trl, "SFTConfig", TrainingArguments)
    args_params = inspect.signature(ArgsCls.__init__).parameters
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters

    args_kwargs: Dict[str, Any] = {
        "output_dir": args.adapter_dir,
        "per_device_train_batch_size": profile["per_device_train_batch_size"],
        "gradient_accumulation_steps": profile["gradient_accumulation_steps"],
        "learning_rate": spec.learning_rate,
        "num_train_epochs": spec.num_train_epochs,
        "fp16": profile["fp16"],
        "logging_steps": spec.logging_steps,
        "save_steps": spec.save_steps,
        "eval_steps": spec.eval_steps,
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "seed": spec.seed,
        "report_to": "none",
    }
    if "bf16" in args_params:
        args_kwargs["bf16"] = profile["bf16"]
    if "per_device_eval_batch_size" in args_params:
        args_kwargs["per_device_eval_batch_size"] = profile["per_device_eval_batch_size"]
    if "optim" in args_params:
        args_kwargs["optim"] = spec.optim
    if "warmup_ratio" in args_params:
        args_kwargs["warmup_ratio"] = spec.warmup_ratio
    if "gradient_checkpointing_kwargs" in args_params:
        args_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if args.max_steps and args.max_steps > 0 and "max_steps" in args_params:
        args_kwargs["max_steps"] = args.max_steps

    if "eval_strategy" in args_params:
        args_kwargs["eval_strategy"] = "steps"
    elif "evaluation_strategy" in args_params:
        args_kwargs["evaluation_strategy"] = "steps"

    if "dataset_text_field" in args_params:
        args_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in args_params:
        args_kwargs["max_seq_length"] = spec.max_seq_length
    elif "max_length" in args_params:
        args_kwargs["max_length"] = spec.max_seq_length

    training_args = ArgsCls(**args_kwargs)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "train_dataset": dataset["train"],
        "eval_dataset": val_ds,
        "peft_config": lora_config,
        "args": training_args,
    }
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_params and "dataset_text_field" not in args_kwargs:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_params and "max_seq_length" not in args_kwargs and "max_length" not in args_kwargs:
        trainer_kwargs["max_seq_length"] = spec.max_seq_length

    trainer = SFTTrainer(**trainer_kwargs)

    # On T4 (fp16 GradScaler), master trainable LoRA weights must be float32 to avoid unscale crashes
    if profile["fp16"]:
        for _, param in trainer.model.named_parameters():
            if param.requires_grad and param.dtype != torch.float32:
                param.data = param.data.to(torch.float32)

    if hasattr(trainer.model, "get_nb_trainable_parameters"):
        trainable_params, all_params = trainer.model.get_nb_trainable_parameters()
    else:
        trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in trainer.model.parameters())

    last_ckpt = None
    adapter_path = Path(args.adapter_dir)
    if not args.no_resume and adapter_path.exists():
        last_ckpt = get_last_checkpoint(str(adapter_path))
        if last_ckpt:
            print(f"Resuming QLoRA training from Google Drive checkpoint: {last_ckpt}")

    result = trainer.train(resume_from_checkpoint=last_ckpt)
    trainer.model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)

    eval_loss = None
    for entry in reversed(getattr(trainer.state, "log_history", [])):
        if "eval_loss" in entry:
            eval_loss = round(float(entry["eval_loss"]), 4)
            break

    runtime_seconds = round(time.perf_counter() - t0, 2)
    return {
        "mode": "colab_gpu_qlora",
        "train_loss": round(float(result.training_loss), 4),
        "eval_loss": eval_loss,
        "global_step": int(result.global_step),
        "runtime_seconds": runtime_seconds,
        "resumed_from_checkpoint": last_ckpt or "",
        "trainable_params": int(trainable_params),
        "all_params": int(all_params),
        "trainable_pct": round((trainable_params / max(1, all_params)) * 100.0, 4),
        "hardware": profile,
        "config": spec.model_dump(),
    }


def _build_spec(args: argparse.Namespace) -> QLoRAConfigSpec:
    data = read_json(Path(args.config)) if args.config else {}
    overrides = {
        "base_model_id": args.base_model,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "learning_rate": args.lr,
        "max_seq_length": args.max_seq_length,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "eval_steps": args.eval_steps,
        "eval_samples": args.eval_samples,
    }
    for key, val in overrides.items():
        if val is not None:
            data[key] = val
    if args.no_auto_hardware:
        data["auto_hardware"] = False
    return QLoRAConfigSpec(**data)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    spec = _build_spec(args)

    if args.dry_run:
        payload = {
            "mode": "dry_run_mock",
            "train_loss": 0.412,
            "eval_loss": 0.398,
            "global_step": 10 if args.max_steps <= 0 else args.max_steps,
            "runtime_seconds": 0.01,
            "resumed_from_checkpoint": "",
            "trainable_params": 28_311_552,
            "all_params": 7_643_928_064,
            "trainable_pct": 0.3704,
            "hardware": resolve_gpu_profile(
                spec,
                gpu_name="CPU_DRY_RUN",
                vram_gb=0.0,
                bf16_supported=False,
                explicit_batch_override=True,
                no_auto_hardware=True,
            ),
            "config": spec.model_dump(),
        }
    else:
        payload = _train_on_colab_gpu(args, spec)

    write_json(Path(args.metrics_out), payload)
    print(f"Training ({payload['mode']}): loss={payload['train_loss']:.4f}, steps={payload['global_step']}")


if __name__ == "__main__":
    main()
