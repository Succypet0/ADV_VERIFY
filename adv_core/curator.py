"""Dataset curation helpers for `falsification-10k` triples."""

import ast
import json
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel

from adv_core.sandbox import SandboxRunner


class FalsificationTriple(BaseModel):
    """A verified (problem, flawed_solution, minimal_counter_example) training triple."""

    triple_id: str
    problem: str
    flawed_solution: str
    minimal_counter_example: str
    mutation_type: str
    failure_trace: str


class _BoundaryMutator(ast.NodeTransformer):
    """Deterministic AST mutator that introduces realistic off-by-one / sign bugs."""

    def __init__(self, target_kind: str) -> None:
        self.target_kind = target_kind
        self.mutated = False

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if self.mutated or not node.ops:
            return node
        op = node.ops[0]
        if self.target_kind == "lt_to_lte" and isinstance(op, ast.Lt):
            node.ops[0] = ast.LtE()
            self.mutated = True
        elif self.target_kind == "gt_to_gte" and isinstance(op, ast.Gt):
            node.ops[0] = ast.GtE()
            self.mutated = True
        elif self.target_kind == "eq_to_neq" and isinstance(op, ast.Eq):
            node.ops[0] = ast.NotEq()
            self.mutated = True
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if self.mutated:
            return node
        if self.target_kind == "add_to_sub" and isinstance(node.op, ast.Add):
            node.op = ast.Sub()
            self.mutated = True
        elif self.target_kind == "sub_to_add" and isinstance(node.op, ast.Sub):
            node.op = ast.Add()
            self.mutated = True
        return node


def mutate_python_code(code: str, mutation_kind: str) -> Optional[str]:
    """Apply a single deterministic AST mutation; returns None if pattern not found."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    mutator = _BoundaryMutator(mutation_kind)
    new_tree = mutator.visit(tree)
    if not mutator.mutated:
        return None
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


def verify_and_build_triple(
    triple_id: str,
    problem: str,
    flawed_solution: str,
    candidate_counter_example: str,
    mutation_type: str = "synthetic",
) -> Optional[FalsificationTriple]:
    """Keep a triple ONLY if SandboxRunner proves the counter-example falsifies the flawed code."""
    res = SandboxRunner.execute(flawed_solution, candidate_counter_example, timeout_seconds=2.0)
    if res.passed or res.error_type in ("SyntaxError", "SecurityViolation"):
        return None
    return FalsificationTriple(
        triple_id=triple_id,
        problem=problem,
        flawed_solution=flawed_solution,
        minimal_counter_example=candidate_counter_example,
        mutation_type=mutation_type,
        failure_trace=res.stderr.strip()[:500],
    )


def format_for_sft_chat(triple: FalsificationTriple) -> dict:
    """Format a verified triple as an instruction-tuning chat sample for QLoRA SFTTrainer."""
    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an Adversarial Skeptic. Given a problem and a candidate Python solution, "
                    "output minimal executable Python `assert` code that falsifies the candidate."
                ),
            },
            {
                "role": "user",
                "content": f"Problem:\n{triple.problem}\n\nCandidate Solution:\n```python\n{triple.flawed_solution}\n```",
            },
            {
                "role": "assistant",
                "content": f"```python\n{triple.minimal_counter_example}\n```",
            },
        ]
    }


def export_triples_jsonl(triples: List[FalsificationTriple], output_path: Path, sft_format: bool = False) -> int:
    """Write verified triples to JSONL (raw or SFT chat format)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for t in triples:
            payload = format_for_sft_chat(t) if sft_format else t.model_dump()
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(triples)
