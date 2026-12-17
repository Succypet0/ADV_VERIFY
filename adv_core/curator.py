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
        and not node.decorator_list
    ]
    has_top_assert = any(isinstance(node, ast.Assert) for node in tree.body)
    if not test_calls and not has_top_assert:
        return ""
    if test_calls:
        cleaned = f"{cleaned}\n\n" + "\n".join(test_calls)
    return cleaned


def extract_minimal_counter_example(flawed_solution: str, tests_code: str, stderr_hint: str = "") -> str:
    """Extract a single minimal failing assertion or test block from a multi-test suite."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(tests_code)
    except SyntaxError:
        return tests_code

    preamble_nodes = [
        n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign))
    ]
    preamble = "\n".join(ast.unparse(n) for n in preamble_nodes).strip()

    def _with_preamble(body_str: str) -> str:
        return f"{preamble}\n{body_str}".strip() if preamble else body_str.strip()

    candidates: List[Tuple[str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assert):
            s = ast.unparse(node)
            candidates.append((s, _with_preamble(s)))
        elif isinstance(node, ast.FunctionDef) and node.name.startswith("test_") and not node.args.args:
            if all(isinstance(st, ast.Assert) for st in node.body):
                for st in node.body:
                    s = ast.unparse(st)
                    candidates.append((node.name, _with_preamble(s)))
            else:
                body_src = "\n".join(ast.unparse(st) for st in node.body)
                candidates.append((node.name, _with_preamble(body_src)))

    if not candidates:
        return tests_code

    # Prioritize candidates mentioned in the traceback hint so we usually find it on the first check
    prioritized = sorted(
        candidates,
        key=lambda item: (0 if (item[0] and item[0] in stderr_hint) else 1),
    )
    for _, snippet in prioritized[:5]:
        res = SandboxRunner.execute(flawed_solution, snippet, timeout_seconds=0.75)
        if not res.passed and res.error_type not in ("SyntaxError", "SecurityViolation", "TimeoutError"):
            return snippet
    return tests_code


def verify_and_build_triple(
    triple_id: str,
    problem: str,
    flawed_solution: str,
    candidate_counter_example: str,
    mutation_type: str = "synthetic",
    timeout_seconds: float = 0.75,
    minimize: bool = True,
) -> Optional[FalsificationTriple]:
    """Keep a triple ONLY if SandboxRunner proves the counter-example falsifies the flawed code."""
    res = SandboxRunner.execute(flawed_solution, candidate_counter_example, timeout_seconds=timeout_seconds)
    if res.passed or res.error_type in ("SyntaxError", "SecurityViolation", "TimeoutError"):
        return None
    minimal_ce = (
        extract_minimal_counter_example(flawed_solution, candidate_counter_example, res.stderr)
        if minimize
        else candidate_counter_example
    )
    return FalsificationTriple(
        triple_id=triple_id,
        problem=problem,
        flawed_solution=flawed_solution,
        minimal_counter_example=minimal_ce,
        mutation_type=mutation_type,
        failure_trace=res.stderr.strip()[:500],
    )


def _infer_base_task_id(triple_id: str) -> str:
    match = re.match(r"^([a-zA-Z]+_\d+)", triple_id)
    if match:
        return match.group(1)
    return triple_id.rsplit("_", 1)[0] if "_" in triple_id else triple_id


def format_for_sft_chat(triple: FalsificationTriple) -> dict:
    """Format a verified triple as a full SFTRecord-compatible JSON object for Stage 1 & QLoRA."""
    return {
        "triple_id": triple.triple_id,
        "base_task_id": _infer_base_task_id(triple.triple_id),
        "mutation_type": triple.mutation_type,
        "problem": triple.problem,
        "flawed_solution": triple.flawed_solution,
        "minimal_counter_example": triple.minimal_counter_example,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an adversarial code skeptic. Given a problem and candidate Python solution, "
                    "output ONLY a minimal executable Python assert statement that falsifies the code."
                ),
            },
            {
                "role": "user",
                "content": f"Problem:\n{triple.problem}\n\nCandidate Solution:\n```python\n{triple.flawed_solution}\n```",
            },
            {
                "role": "assistant",
                "content": triple.minimal_counter_example,
            },
        ],
    }


def export_triples_jsonl(triples: List[FalsificationTriple], output_path: Path, sft_format: bool = False) -> int:
    """Write verified triples to JSONL (raw or SFT chat format)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for t in triples:
            payload = format_for_sft_chat(t) if sft_format else t.model_dump()
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(triples)
