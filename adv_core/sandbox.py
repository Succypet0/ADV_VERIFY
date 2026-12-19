"""Tier 2 Deterministic Python Execution Sandbox with AST Security & Resource Limits."""

import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import FrozenSet, Tuple

from adv_core.models import SandboxResult


def extract_python_code(text: str) -> str:
    """Extract Python code from markdown fenced blocks, or return stripped text."""
    if not text:
        return ""
    pattern = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = pattern.findall(text)
    if matches:
        return "\n\n".join(m.strip() for m in matches if m.strip())
    return text.strip()


class SandboxRunner:
    """Isolated subprocess executor with deterministic AST security checks and timeouts."""

    ALLOWED_MODULES: FrozenSet[str] = frozenset(
        {
            "math",
            "itertools",
            "functools",
            "collections",
            "re",
            "typing",
            "heapq",
            "bisect",
            "fractions",
            "decimal",
            "string",
            "random",
        }
    )

    DISALLOWED_CALLS: FrozenSet[str] = frozenset(
        {
            "eval",
            "exec",
            "open",
            "compile",
            "__import__",
            "input",
            "breakpoint",
            "globals",
            "locals",
            "vars",
            "getattr",
            "setattr",
            "delattr",
        }
    )

    DISALLOWED_ATTRS: FrozenSet[str] = frozenset(
        {
            "__subclasses__",
            "__globals__",
            "__builtins__",
            "__code__",
            "__import__",
            "__bases__",
            "__mro__",
        }
    )

    @classmethod
    def validate_ast(cls, code: str) -> Tuple[bool, str]:
        """Inspect Python AST for disallowed imports, builtins, or dunder escapes."""
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            return False, f"SyntaxError: {exc}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    if root_mod not in cls.ALLOWED_MODULES:
                        return False, f"SecurityViolation: Disallowed import '{alias.name}'"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    if root_mod not in cls.ALLOWED_MODULES:
                        return False, f"SecurityViolation: Disallowed from-import '{node.module}'"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in cls.DISALLOWED_CALLS:
                    return False, f"SecurityViolation: Disallowed call '{node.func.id}()'"
            elif isinstance(node, ast.Attribute):
                if node.attr in cls.DISALLOWED_ATTRS:
                    return False, f"SecurityViolation: Disallowed attribute '{node.attr}'"

        return True, "AST validation passed"

    @staticmethod
    def _build_resource_preamble(max_memory_mb: int) -> str:
        """Generate a POSIX-safe memory limit preamble (no-op on Windows)."""
        mem_bytes = max_memory_mb * 1024 * 1024
        return (
            "try:\n"
            "    import resource as _res\n"
            f"    _res.setrlimit(_res.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
            "except Exception:\n"
            "    pass\n\n"
        )

    @classmethod
    def execute(
        cls,
        code: str,
        test_code: str = "",
        timeout_seconds: float = 2.0,
        max_memory_mb: int = 256,
    ) -> SandboxResult:
        """Validate AST and execute candidate code + test code in an isolated subprocess."""
        combined_user_code = f"{code}\n\n# --- Test Execution ---\n{test_code}".strip()
        is_valid, msg = cls.validate_ast(combined_user_code)
        if not is_valid:
            error_type = "SyntaxError" if msg.startswith("SyntaxError") else "SecurityViolation"
            return SandboxResult(
                passed=False,
                exit_code=-1,
                stderr=msg,
                error_type=error_type,
            )

        script_payload = cls._build_resource_preamble(max_memory_mb) + combined_user_code

        with tempfile.NamedTemporaryFile(
            suffix=".py", delete=False, mode="w", encoding="utf-8"
        ) as tmp:
            tmp.write(script_payload)
            tmp_path = tmp.name

        start_time = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            passed = proc.returncode == 0
            return SandboxResult(
                passed=passed,
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr="" if passed else proc.stderr,
                error_type="" if passed else "RuntimeOrAssertionError",
                timed_out=False,
                execution_time_ms=round(elapsed_ms, 2),
            )
        except subprocess.TimeoutExpired:
            elapsed_ms = (time.perf_counter() - start_time) * 1000.0
            return SandboxResult(
                passed=False,
                exit_code=-2,
                stderr=f"TimeoutExpired: Execution exceeded {timeout_seconds}s limit",
                error_type="TimeoutExpired",
                timed_out=True,
                execution_time_ms=round(elapsed_ms, 2),
            )
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
