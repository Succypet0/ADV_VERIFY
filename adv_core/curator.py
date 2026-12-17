"""Dataset curation helpers for `falsification-10k` triples."""

import ast
import json
import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

from pydantic import BaseModel

from adv_core.sandbox import SandboxRunner


ALL_MUTATION_KINDS: Tuple[str, ...] = (
    "lt_to_lte",
    "gt_to_gte",
    "eq_to_neq",
    "lte_to_lt",
    "gte_to_gt",
    "neq_to_eq",
    "add_to_sub",
    "sub_to_add",
    "mul_to_floordiv",
    "and_to_or",
    "or_to_and",
    "negate_if_condition",
    "off_by_one_const",
)

_CMP_MAP: Dict[str, Tuple[Type[ast.cmpop], Type[ast.cmpop]]] = {
    "lt_to_lte": (ast.Lt, ast.LtE),
    "gt_to_gte": (ast.Gt, ast.GtE),
    "eq_to_neq": (ast.Eq, ast.NotEq),
    "lte_to_lt": (ast.LtE, ast.Lt),
    "gte_to_gt": (ast.GtE, ast.Gt),
    "neq_to_eq": (ast.NotEq, ast.Eq),
}

_BINOP_MAP: Dict[str, Tuple[Type[ast.operator], Type[ast.operator]]] = {
    "add_to_sub": (ast.Add, ast.Sub),
    "sub_to_add": (ast.Sub, ast.Add),
    "mul_to_floordiv": (ast.Mult, ast.FloorDiv),
}

_BOOLOP_MAP: Dict[str, Tuple[Type[ast.boolop], Type[ast.boolop]]] = {
    "and_to_or": (ast.And, ast.Or),
    "or_to_and": (ast.Or, ast.And),
}


class FalsificationTriple(BaseModel):
    """A verified (problem, flawed_solution, minimal_counter_example) training triple."""

    triple_id: str
    problem: str
    flawed_solution: str
    minimal_counter_example: str
    mutation_type: str
    failure_trace: str


class _BoundaryMutator(ast.NodeTransformer):
    """Deterministic AST mutator supporting multi-site occurrence-indexed faults."""

    def __init__(self, target_kind: str, target_index: int = 0) -> None:
        self.target_kind = target_kind
        self.target_index = target_index
        self.seen = 0
        self.mutated = False

    def _should_mutate(self) -> bool:
        if self.mutated:
            return False
        if self.seen == self.target_index:
            self.mutated = True
            return True
        self.seen += 1
        return False

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if not node.ops or self.target_kind not in _CMP_MAP:
            return node
        src_op, dst_op = _CMP_MAP[self.target_kind]
        if isinstance(node.ops[0], src_op) and self._should_mutate():
            node.ops[0] = dst_op()
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if self.target_kind not in _BINOP_MAP:
            return node
        src_op, dst_op = _BINOP_MAP[self.target_kind]
        if isinstance(node.op, src_op) and self._should_mutate():
            node.op = dst_op()
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        if self.target_kind not in _BOOLOP_MAP:
            return node
        src_op, dst_op = _BOOLOP_MAP[self.target_kind]
        if isinstance(node.op, src_op) and self._should_mutate():
            node.op = dst_op()
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if self.target_kind == "negate_if_condition" and self._should_mutate():
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
        return node

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if (
            self.target_kind == "off_by_one_const"
            and type(node.value) is int
            and node.value in (0, 1)
            and self._should_mutate()
        ):
            node.value = 1 - node.value
        return node


def mutate_python_code(code: str, mutation_kind: str, target_index: int = 0) -> Optional[str]:
    """Apply a single deterministic AST mutation at occurrence `target_index`; returns None if not found."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    mutator = _BoundaryMutator(mutation_kind, target_index=target_index)
    new_tree = mutator.visit(tree)
    if not mutator.mutated:
        return None
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


def generate_all_mutants(
    code: str,
    max_per_code: int = 15,
    max_sites_per_kind: int = 3,
) -> List[Tuple[str, str]]:
    """Generate up to `max_per_code` unique (mutation_kind, mutated_code) pairs."""
    seen_code = {code.strip()}
    results: List[Tuple[str, str]] = []
    for kind in ALL_MUTATION_KINDS:
        for idx in range(max_sites_per_kind):
            mutated = mutate_python_code(code, kind, target_index=idx)
            if mutated is None:
                break
            norm = mutated.strip()
            if norm not in seen_code:
                seen_code.add(norm)
                label = kind if idx == 0 else f"{kind}@{idx}"
                results.append((label, mutated))
                if len(results) >= max_per_code:
                    return results
    return results


def adapt_kodcode_tests(tests_code: str) -> str:
    """Convert pytest-style KodCode test blocks into standalone executable assertions."""
    if not tests_code or "pytest." in tests_code or "@pytest." in tests_code:
        return ""
    cleaned_lines = [
        line
        for line in tests_code.splitlines()
        if not re.match(r"^\s*(from\s+solution\s+import\b|import\s+pytest\b|from\s+pytest\s+import\b)", line)
    ]
    cleaned = "\n".join(cleaned_lines).strip()
    if not cleaned:
        return ""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(cleaned)
    except SyntaxError:
        return ""
    test_calls = [
        f"{node.name}()"
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name.startswith("test_")
        and not node.args.args
    ]
    if test_calls:
        cleaned = f"{cleaned}\n\n" + "\n".join(test_calls)
    return cleaned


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
