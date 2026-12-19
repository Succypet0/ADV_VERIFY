"""Shared paths, schemas, group-splitting, and QLoRA config for ADV-VERIFY training."""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_DIR = ROOT / "data"
SAMPLE_DATA_PATH = DATA_DIR / "sample" / "falsification_sample.jsonl"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"
CHARTS_DIR = OUTPUT_DIR / "charts"

RANDOM_STATE = 42
BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"


class ChatMessage(BaseModel):
    role: str
    content: str


class SFTRecord(BaseModel):
    """Validated SFT training record for the ADV-VERIFY Skeptic."""

    triple_id: str
    base_task_id: str = ""
    mutation_type: str
    problem: str
    flawed_solution: str
    minimal_counter_example: str
    messages: List[ChatMessage] = Field(min_length=2)


class QLoRAConfigSpec(BaseModel):
    """Colab GPU (L4 / A100 / T4) 4-bit QLoRA hyperparameters."""

    base_model_id: str = BASE_MODEL_ID
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: List[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
    )
    max_seq_length: int = 1024
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    num_train_epochs: int = 2
    warmup_ratio: float = 0.05
    save_steps: int = 100
    eval_steps: int = 200
    eval_samples: int = 256
    per_device_eval_batch_size: int = 2
    optim: str = "paged_adamw_8bit"
    auto_hardware: bool = True
    logging_steps: int = 20
    fp16: bool = True
    seed: int = RANDOM_STATE


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def infer_base_task_id(triple_id: str, explicit_base: str = "") -> str:
    """Derive a stable base_task_id so mutants of the same problem stay in one split."""
    if explicit_base.strip():
        return explicit_base.strip()
    match = re.match(r"^([a-zA-Z]+_\d+)", triple_id)
    if match:
        return match.group(1)
    return triple_id.rsplit("_", 1)[0] if "_" in triple_id else triple_id


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def group_split_records(
    records: List[SFTRecord],
    val_ratio: float = 0.2,
    seed: int = RANDOM_STATE,
) -> Tuple[List[SFTRecord], List[SFTRecord]]:
    """Split records by base_task_id so no base problem leaks across train and val."""
    groups: Dict[str, List[SFTRecord]] = {}
    for rec in records:
        key = infer_base_task_id(rec.triple_id, rec.base_task_id)
        groups.setdefault(key, []).append(rec)

    keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    val_group_count = max(1, int(round(len(keys) * val_ratio))) if len(keys) > 1 else 0
    val_keys = set(keys[:val_group_count])

    train_records: List[SFTRecord] = []
    val_records: List[SFTRecord] = []
    for k in keys:
        if k in val_keys:
            val_records.extend(groups[k])
        else:
            train_records.extend(groups[k])
    return train_records, val_records


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")
