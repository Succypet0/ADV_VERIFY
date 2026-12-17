"""Stage 3: 4-bit QLoRA SFTTrainer for Qwen2.5-Coder-7B Skeptic (Colab Free T4)."""

from __future__ import annotations

import argparse
from pathlib import Path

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
    parser.add_argument("--dry-run", action="store_true", help="Validate config without loading 7B weights.")
    return parser.parse_args()


def _train_on_colab_gpu(args: argparse.Namespace, spec: QLoRAConfigSpec) -> dict:
    import inspect
    import torch
    import trl
    from datasets import load_dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
    from trl import SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Per AGENTS.md, never run QLoRA training locally. "
            "Execute this script on Google Colab Free T4 or pass --dry-run."
        )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        spec.base_model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=spec.lora_r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        target_modules=spec.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = load_dataset("json", data_files={"train": args.train, "validation": args.val})

    def _format_chat(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    dataset = dataset.map(_format_chat)

    ArgsCls = getattr(trl, "SFTConfig", TrainingArguments)
    args_params = inspect.signature(ArgsCls.__init__).parameters
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters

    args_kwargs = {
        "output_dir": args.adapter_dir,
        "per_device_train_batch_size": spec.per_device_train_batch_size,
        "gradient_accumulation_steps": spec.gradient_accumulation_steps,
        "learning_rate": spec.learning_rate,
        "num_train_epochs": spec.num_train_epochs,
        "warmup_ratio": spec.warmup_ratio,
        "fp16": spec.fp16,
        "logging_steps": spec.logging_steps,
        "save_steps": spec.save_steps,
        "eval_steps": spec.save_steps,
        "save_total_limit": 2,
        "gradient_checkpointing": True,
        "seed": spec.seed,
        "report_to": "none",
    }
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

    trainer_kwargs = {
        "model": model,
        "train_dataset": dataset["train"],
        "eval_dataset": dataset["validation"],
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
    result = trainer.train()
    trainer.model.save_pretrained(args.adapter_dir)
    tokenizer.save_pretrained(args.adapter_dir)

    return {
        "mode": "colab_gpu_qlora",
        "train_loss": float(result.training_loss),
        "global_step": int(result.global_step),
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
    }
    for key, val in overrides.items():
        if val is not None:
            data[key] = val
    return QLoRAConfigSpec(**data)


def main() -> None:
    args = parse_args()
    ensure_dirs()
    spec = _build_spec(args)

    if args.dry_run:
        payload = {
            "mode": "dry_run_mock",
            "train_loss": 0.412,
            "global_step": 10,
            "config": spec.model_dump(),
        }
    else:
        payload = _train_on_colab_gpu(args, spec)

    write_json(Path(args.metrics_out), payload)
    print(f"Training ({payload['mode']}): loss={payload['train_loss']:.4f}, steps={payload['global_step']}")


if __name__ == "__main__":
    main()
