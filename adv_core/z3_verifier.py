"""Tier 3 Z3 SMT Formal Verification Engine with AST-Guided Tactic Routing."""

import ast
import time
from typing import Any, Callable, Dict, Optional

import z3

from adv_core.models import Z3Result


class Z3Verifier:
    """Formal SMT verifier with AST-guided tactic selection and strict timeouts."""

    BITWISE_NODES = (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift, ast.Invert)
    NONLINEAR_NODES = (ast.Mult, ast.Pow, ast.FloorDiv, ast.Mod)

    @classmethod
    def detect_ast_profile(cls, code: str) -> str:
        """Inspect Python AST to route to the optimal Z3 tactic profile."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return "lia"

        has_bitwise = False
        has_nonlinear = False
        for node in ast.walk(tree):
            if isinstance(node, cls.BITWISE_NODES):
                has_bitwise = True
                break
            if isinstance(node, cls.NONLINEAR_NODES):
                has_nonlinear = True

        if has_bitwise:
            return "bitvec"
        if has_nonlinear:
            return "nra_nia"
        return "lia"

    @staticmethod
    def _build_solver(profile: str) -> z3.Solver:
        """Construct a Z3 solver using tactic pipelines tailored to the AST profile."""
        if profile == "bitvec":
            return z3.Then("simplify", "solve-eqs", "bit-blast", "sat").solver()
        if profile == "nra_nia":
            return z3.Then("simplify", "purify-arith", "nlsat").solver()
        return z3.Solver()

    @staticmethod
    def _extract_model(model: z3.ModelRef) -> Dict[str, Any]:
        """Convert a Z3 satisfying model into a JSON-serializable witness dict."""
        witness: Dict[str, Any] = {}
        for decl in model.decls():
            val = model[decl]
            if z3.is_int_value(val):
                witness[decl.name()] = val.as_long()
            elif z3.is_bv_value(val):
                witness[decl.name()] = val.as_long()
            elif z3.is_bool(val):
                witness[decl.name()] = z3.is_true(val)
            else:
                witness[decl.name()] = str(val)
        return witness

    @classmethod
    def check_constraints(
        cls,
        constraint_builder: Callable[[z3.Solver], None],
        profile: str = "lia",
        timeout_ms: int = 2000,
    ) -> Z3Result:
        """Solve negated property constraints; `sat` means a counter-example was found."""
        start = time.perf_counter()
        try:
            solver = cls._build_solver(profile)
            solver.set("timeout", timeout_ms)
            constraint_builder(solver)
            status = solver.check()

            # Fallback to default solver if specialized tactic returns unknown quickly
            if status == z3.unknown and profile != "lia":
                fallback = z3.Solver()
                fallback.set("timeout", timeout_ms)
                constraint_builder(fallback)
                status = fallback.check()
                solver = fallback
                profile = f"{profile}->default"

            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

            if status == z3.sat:
                witness = cls._extract_model(solver.model())
                return Z3Result(
                    status="sat",
                    counter_example=witness,
                    tactic_used=profile,
                    execution_time_ms=elapsed_ms,
                )
            if status == z3.unsat:
                return Z3Result(
                    status="unsat",
                    tactic_used=profile,
                    execution_time_ms=elapsed_ms,
                )
            return Z3Result(
                status="unknown",
                tactic_used=profile,
                execution_time_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return Z3Result(
                status="error",
                tactic_used=profile,
                execution_time_ms=elapsed_ms,
                error_message=str(exc),
            )
