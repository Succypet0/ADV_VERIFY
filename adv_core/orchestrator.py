"""Asymmetric Zero-Sum Adversarial Verification Orchestrator."""

from typing import Any, Callable, List, Optional

from adv_core.agents import LLMClient
from adv_core.models import (
    CandidateSolution,
    CounterExample,
    ProblemSpec,
    RoundTrace,
    VerificationCertificate,
    Z3Result,
)
from adv_core.sandbox import SandboxRunner, extract_python_code
from adv_core.z3_verifier import Z3Verifier


PROPOSER_SYSTEM_PROMPT = (
    "You are the Proposer in a rigorous engineering verification game. "
    "Write clean, bug-free Python code that handles all edge cases (empty inputs, "
    "negatives, zero, large values, boundary conditions). Return only Python code inside a ```python block."
)

SKEPTIC_SYSTEM_PROMPT = (
    "You are an Adversarial Skeptic whose sole mission is to FALSIFY the candidate Python solution. "
    "Do NOT be polite or agreeable. Hunt for edge cases (negative numbers, empty arrays, overflow, "
    "off-by-one errors, type traps). Write minimal executable Python `assert` statements that will "
    "CRASH or FAIL if the candidate has any bug. Return only Python test code inside a ```python block."
)

ARBITER_SYSTEM_PROMPT = (
    "You are the Arbiter. Summarize why the surviving candidate solution is verified after "
    "passing deterministic adversarial testing."
)


class BudgetExceededError(RuntimeError):
    """Raised when estimated API spend reaches the configured dollar ceiling."""


class AdvVerifyOrchestrator:
    """Coordinates Proposer -> Skeptic -> Deterministic Sandbox -> Arbiter."""

    def __init__(
        self,
        proposer: LLMClient,
        skeptic: LLMClient,
        arbiter: Optional[LLMClient] = None,
        max_rounds: int = 3,
        timeout_seconds: float = 2.0,
        max_memory_mb: int = 256,
        cost_per_1k_tokens_usd: float = 0.002,
        max_budget_usd: float = 9.50,
        enable_z3: bool = False,
    ) -> None:
        self.proposer = proposer
        self.skeptic = skeptic
        self.arbiter = arbiter
        self.max_rounds = max_rounds
        self.timeout_seconds = timeout_seconds
        self.max_memory_mb = max_memory_mb
        self.cost_per_1k_tokens_usd = cost_per_1k_tokens_usd
        self.max_budget_usd = max_budget_usd
        self.enable_z3 = enable_z3
        self.cumulative_cost_usd = 0.0

    def _track_cost(self, tokens: int) -> float:
        delta = (tokens / 1000.0) * self.cost_per_1k_tokens_usd
        self.cumulative_cost_usd += delta
        if self.cumulative_cost_usd > self.max_budget_usd:
            raise BudgetExceededError(
                f"Estimated spend ${self.cumulative_cost_usd:.4f} exceeded cap ${self.max_budget_usd:.2f}."
            )
        return delta

    async def verify(
        self,
        problem: ProblemSpec,
        z3_constraint_builder: Optional[Callable[[str, Any], None]] = None,
    ) -> VerificationCertificate:
        """Run the zero-sum adversarial verification loop on a single problem."""
        traces: List[RoundTrace] = []
        total_tokens = 0
        run_cost_usd = 0.0
        feedback = ""
        last_code = ""

        for round_num in range(1, self.max_rounds + 1):
            proposer_prompt = problem.prompt
            if feedback:
                proposer_prompt += (
                    f"\n\nYour previous solution was FALSIFIED in Round {round_num - 1}.\n"
                    f"Failing Counter-Example & Trace:\n{feedback}\n"
                    "Fix the root cause and return the corrected Python implementation."
                )

            prop_resp = await self.proposer.generate(PROPOSER_SYSTEM_PROMPT, proposer_prompt)
            total_tokens += prop_resp.total_tokens
            run_cost_usd += self._track_cost(prop_resp.total_tokens)
            extracted_code = extract_python_code(prop_resp.content)
            last_code = extracted_code

            candidate = CandidateSolution(
                raw_response=prop_resp.content,
                extracted_code=extracted_code,
                model_name=prop_resp.model,
                tokens_used=prop_resp.total_tokens,
            )

            skeptic_prompt = (
                f"Problem:\n{problem.prompt}\n\n"
                f"Candidate Solution:\n```python\n{extracted_code}\n```\n\n"
                "Write executable Python assertions to break this candidate."
            )
            skep_resp = await self.skeptic.generate(SKEPTIC_SYSTEM_PROMPT, skeptic_prompt)
            total_tokens += skep_resp.total_tokens
            run_cost_usd += self._track_cost(skep_resp.total_tokens)
            test_code = extract_python_code(skep_resp.content)

            counter_example = CounterExample(
                test_code=test_code,
                model_name=skep_resp.model,
                tokens_used=skep_resp.total_tokens,
            )

            # Tier 2 Deterministic Execution
            sandbox_res = SandboxRunner.execute(
                code=extracted_code,
                test_code=test_code,
                timeout_seconds=self.timeout_seconds,
                max_memory_mb=self.max_memory_mb,
            )

            falsified = not sandbox_res.passed
            traces.append(
                RoundTrace(
                    round_num=round_num,
                    candidate=candidate,
                    counter_example=counter_example,
                    sandbox_result=sandbox_res,
                    falsified=falsified,
                )
            )

            if falsified:
                feedback = (
                    f"Test:\n{test_code}\n\n"
                    f"Error ({sandbox_res.error_type}):\n{sandbox_res.stderr}"
                )
                continue

            # Candidate survived Skeptic's attack; run optional reference tests if provided
            if problem.reference_tests:
                ref_res = SandboxRunner.execute(
                    code=extracted_code,
                    test_code=problem.reference_tests,
                    timeout_seconds=self.timeout_seconds,
                    max_memory_mb=self.max_memory_mb,
                )
                if not ref_res.passed:
                    feedback = f"Reference test failed:\n{ref_res.stderr}"
                    traces[-1].falsified = True
                    continue

            # Tier 3 Z3 SMT Formal Verification (when enabled or constraint builder supplied)
            if self.enable_z3 or z3_constraint_builder is not None:
                profile = Z3Verifier.detect_ast_profile(extracted_code)
                if z3_constraint_builder is not None:
                    z3_res = Z3Verifier.check_constraints(
                        lambda solver: z3_constraint_builder(extracted_code, solver),
                        profile=profile,
                        timeout_ms=int(self.timeout_seconds * 1000),
                    )
                    traces[-1].z3_result = z3_res
                    if z3_res.status == "sat":
                        feedback = (
                            f"Z3 Formal Counter-Example ({z3_res.tactic_used}): "
                            f"{z3_res.counter_example}"
                        )
                        traces[-1].falsified = True
                        continue
                else:
                    traces[-1].z3_result = Z3Result(status="skipped", tactic_used=profile)

            arbiter_notes = f"Verified in {round_num} round(s); survived adversarial falsification."
            if self.arbiter is not None:
                arb_resp = await self.arbiter.generate(
                    ARBITER_SYSTEM_PROMPT,
                    f"Problem: {problem.prompt}\nVerified Code:\n{extracted_code}",
                )
                total_tokens += arb_resp.total_tokens
                run_cost_usd += self._track_cost(arb_resp.total_tokens)
                arbiter_notes = arb_resp.content.strip() or arbiter_notes

            return VerificationCertificate(
                problem_id=problem.problem_id,
                verified=True,
                final_solution=extracted_code,
                rounds_taken=round_num,
                total_tokens=total_tokens,
                estimated_cost_usd=round(run_cost_usd, 6),
                arbiter_notes=arbiter_notes,
                traces=traces,
            )

        return VerificationCertificate(
            problem_id=problem.problem_id,
            verified=False,
            final_solution=last_code,
            rounds_taken=self.max_rounds,
            total_tokens=total_tokens,
            estimated_cost_usd=round(run_cost_usd, 6),
            arbiter_notes=f"Failed verification after {self.max_rounds} adversarial rounds.",
            traces=traces,
        )
