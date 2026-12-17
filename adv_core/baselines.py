"""Baseline runners (Single CoT, Naive Debate) and JSONL resume helpers for Colab evals."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from pydantic import BaseModel

from adv_core.agents import LLMClient
from adv_core.models import ProblemSpec
from adv_core.orchestrator import AdvVerifyOrchestrator
from adv_core.sandbox import SandboxRunner, extract_python_code


class EvalRecord(BaseModel):
    """Single problem evaluation record saved incrementally to JSONL."""

    problem_id: str
    method: str  # "single_cot" | "naive_debate" | "adv_verify_prompted" | "adv_verify_finetuned"
    passed: bool
    rounds_taken: int = 1
    falsified_count: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error_type: str = ""


def load_completed_ids(jsonl_path: Path, method: str) -> Set[str]:
    """Load already-evaluated problem IDs for resume-on-interrupt in Colab."""
    if not jsonl_path.exists():
        return set()
    completed: Set[str] = set()
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("method") == method and "problem_id" in rec:
                    completed.add(rec["problem_id"])
            except json.JSONDecodeError:
                continue
    return completed


def append_eval_record(jsonl_path: Path, record: EvalRecord) -> None:
    """Append a single EvalRecord atomically to a JSONL file."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def summarize_records(jsonl_path: Path) -> Dict[str, Dict[str, Any]]:
    """Compute Pass@1, avg rounds, and total cost per method from JSONL."""
    by_method: Dict[str, List[EvalRecord]] = {}
    if not jsonl_path.exists():
        return {}
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = EvalRecord.model_validate_json(line)
                by_method.setdefault(rec.method, []).append(rec)

    summary: Dict[str, Dict[str, Any]] = {}
    for method, recs in by_method.items():
        n = len(recs)
        passed = sum(1 for r in recs if r.passed)
        summary[method] = {
            "count": n,
            "passed": passed,
            "pass_at_1": round((passed / n) * 100.0, 2) if n else 0.0,
            "avg_rounds": round(sum(r.rounds_taken for r in recs) / n, 2) if n else 0.0,
            "total_tokens": sum(r.total_tokens for r in recs),
            "total_cost_usd": round(sum(r.estimated_cost_usd for r in recs), 4),
        }
    return summary


async def run_single_cot(
    proposer: LLMClient,
    problem: ProblemSpec,
    cost_per_1k_tokens_usd: float = 0.002,
) -> EvalRecord:
    """Baseline 1: Single-pass Chain-of-Thought solution checked against reference tests."""
    resp = await proposer.generate(
        "Solve the problem in clean Python. Return only code inside a ```python block.",
        problem.prompt,
    )
    code = extract_python_code(resp.content)
    ref_tests = problem.reference_tests or ""
    res = SandboxRunner.execute(code, ref_tests)
    cost = round((resp.total_tokens / 1000.0) * cost_per_1k_tokens_usd, 6)
    return EvalRecord(
        problem_id=problem.problem_id,
        method="single_cot",
        passed=res.passed,
        rounds_taken=1,
        total_tokens=resp.total_tokens,
        estimated_cost_usd=cost,
        error_type=res.error_type,
    )


async def run_naive_debate(
    agent_a: LLMClient,
    agent_b: LLMClient,
    problem: ProblemSpec,
    rounds: int = 2,
    cost_per_1k_tokens_usd: float = 0.002,
) -> EvalRecord:
    """Baseline 2: Symmetric natural-language debate without deterministic sandbox feedback."""
    total_tokens = 0
    resp_a = await agent_a.generate(
        "Solve the problem in Python. Return code inside a ```python block.",
        problem.prompt,
    )
    total_tokens += resp_a.total_tokens
    current_code = extract_python_code(resp_a.content)

    for _ in range(rounds - 1):
        critique = await agent_b.generate(
            "Review this Python solution and suggest improvements if any.",
            f"Problem:\n{problem.prompt}\n\nSolution:\n```python\n{current_code}\n```",
        )
        total_tokens += critique.total_tokens
        resp_a = await agent_a.generate(
            "Refine your Python solution based on the peer review. Return code in a ```python block.",
            f"Problem:\n{problem.prompt}\n\nPrevious:\n{current_code}\n\nReview:\n{critique.content}",
        )
        total_tokens += resp_a.total_tokens
        current_code = extract_python_code(resp_a.content)

    res = SandboxRunner.execute(current_code, problem.reference_tests or "")
    cost = round((total_tokens / 1000.0) * cost_per_1k_tokens_usd, 6)
    return EvalRecord(
        problem_id=problem.problem_id,
        method="naive_debate",
        passed=res.passed,
        rounds_taken=rounds,
        total_tokens=total_tokens,
        estimated_cost_usd=cost,
        error_type=res.error_type,
    )


async def run_adv_verify_eval(
    orchestrator: AdvVerifyOrchestrator,
    problem: ProblemSpec,
    method_label: str = "adv_verify_prompted",
) -> EvalRecord:
    """Evaluate ADV-VERIFY orchestrator and score final solution against reference tests."""
    # Benchmark reference tests are an evaluation oracle only: hide them from the
    # verification loop so ADV-VERIFY never receives ground-truth feedback that the
    # baselines do not, then score the final solution against them below.
    blind_problem = problem.model_copy(update={"reference_tests": None})
    cert = await orchestrator.verify(blind_problem)
    ref_passed = cert.verified
    err = ""
    if problem.reference_tests:
        ref_res = SandboxRunner.execute(cert.final_solution, problem.reference_tests)
        ref_passed = ref_res.passed
        err = ref_res.error_type

    falsified_count = sum(1 for t in cert.traces if t.falsified)
    return EvalRecord(
        problem_id=problem.problem_id,
        method=method_label,
        passed=ref_passed,
        rounds_taken=cert.rounds_taken,
        falsified_count=falsified_count,
        total_tokens=cert.total_tokens,
        estimated_cost_usd=cert.estimated_cost_usd,
        error_type=err,
    )
