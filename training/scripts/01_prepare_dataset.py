"""Stage 1: Validate falsification-10k schema, check decontamination, and group-split."""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from pathlib import Path
from typing import List

from train_utils import (
    OUTPUT_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
    SAMPLE_DATA_PATH,
    SFTRecord,
    display_path,
    ensure_dirs,
    group_split_records,
    infer_base_task_id,
    load_jsonl,
    write_json,
    write_jsonl,
)

from adv_core.decontam import DecontaminationIndex


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and group-split SFT dataset.")
    parser.add_argument("--input", default=str(SAMPLE_DATA_PATH), help="Input SFT JSONL path.")
    parser.add_argument("--train-out", default=str(PROCESSED_DIR / "train_sft.jsonl"))
    parser.add_argument("--val-out", default=str(PROCESSED_DIR / "val_sft.jsonl"))
    parser.add_argument("--stats-out", default=str(OUTPUT_DIR / "dataset_stats.json"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--eval-benchmarks", default="", help="Optional JSONL of held-out benchmark prompts.")
    return parser.parse_args()


def _is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def main() -> None:
    args = parse_args()
    ensure_dirs()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}. Run colab/03_falsification_10k_curator.ipynb "
            "or pass --dry-run to use the bundled sample fixture."
        )

    raw_rows = load_jsonl(input_path)
    decontam = DecontaminationIndex()
    if args.eval_benchmarks and Path(args.eval_benchmarks).exists():
        for r in load_jsonl(Path(args.eval_benchmarks)):
            decontam.add("eval_benchmark", r.get("prompt", ""))

    valid_records: List[SFTRecord] = []
    dropped_syntax = 0
    dropped_decontam = 0

    for row in raw_rows:
        rec = SFTRecord.model_validate(row)
        rec.base_task_id = infer_base_task_id(rec.triple_id, rec.base_task_id)
        if not _is_valid_python(rec.flawed_solution) or not _is_valid_python(rec.minimal_counter_example):
            dropped_syntax += 1
            continue
        if decontam.is_contaminated(rec.problem, rec.flawed_solution):
            dropped_decontam += 1
            continue
        valid_records.append(rec)

    train_recs, val_recs = group_split_records(valid_records, val_ratio=args.val_ratio, seed=RANDOM_STATE)

    train_groups = {r.base_task_id for r in train_recs}
    val_groups = {r.base_task_id for r in val_recs}
    overlap = train_groups & val_groups
    assert not overlap, f"Group leakage detected across splits: {overlap}"

    write_jsonl(Path(args.train_out), [r.model_dump() for r in train_recs])
    write_jsonl(Path(args.val_out), [r.model_dump() for r in val_recs])

    mutation_counts = Counter(r.mutation_type for r in valid_records)
    stats = {
        "input_path": display_path(input_path),
        "raw_rows": len(raw_rows),
        "valid_rows": len(valid_records),
        "dropped_syntax": dropped_syntax,
        "dropped_decontam": dropped_decontam,
        "train_rows": len(train_recs),
        "val_rows": len(val_recs),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "group_overlap": len(overlap),
        "mutation_distribution": dict(sorted(mutation_counts.items())),
    }
    write_json(Path(args.stats_out), stats)
    print(f"Prepared {len(train_recs)} train / {len(val_recs)} val rows (0 group overlap).")


if __name__ == "__main__":
    main()
