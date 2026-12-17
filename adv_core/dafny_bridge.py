"""Lightweight bridge translating quantifier-free Dafny contracts into Z3 FalsificationTriples."""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

from adv_core.curator import FalsificationTriple, mutate_python_code

_UNSUPPORTED_TOKENS = ("forall", "exists", "seq<", "array", "set<", "map<", "old(", "fresh(", "modifies")
_METHOD_RE = re.compile(
    r"method\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<params>[^)]*)\)\s*returns\s*\((?P<rets>[^)]*)\)",
    re.MULTILINE,
)


@dataclass
class DafnyMethodSpec:
    """Parsed quantifier-free Dafny method signature and Hoare contracts."""

    name: str
    params: List[Tuple[str, str]]
    returns: List[Tuple[str, str]]
    requires: List[str]
    ensures: List[str]
    return_expr: Optional[str] = None


def _parse_typed_vars(raw: str) -> Optional[List[Tuple[str, str]]]:
    """Parse `x: int, y: int` into [(x, 'int'), ...]; returns None if unsupported types appear."""
    raw = raw.strip()
    if not raw:
        return []
    out: List[Tuple[str, str]] = []
    for part in raw.split(","):
        if ":" not in part:
            return None
        name, dtype = [s.strip() for s in part.split(":", 1)]
        if dtype not in ("int", "bool") or not name.isidentifier():
            return None
        out.append((name, dtype))
    return out


def _dafny_bool_to_z3(expr: str) -> Optional[str]:
    """Convert a simple quantifier-free Dafny boolean expression into a Z3 Python expression."""
    s = expr.strip().rstrip(";")
    if not s or any(tok in s for tok in _UNSUPPORTED_TOKENS):
        return None
    if "==>" in s:
        parts = s.split("==>", 1)
        lhs, rhs = _dafny_bool_to_z3(parts[0]), _dafny_bool_to_z3(parts[1])
        return f"Implies({lhs}, {rhs})" if lhs and rhs else None
    if "&&" in s:
        subs = [_dafny_bool_to_z3(p) for p in s.split("&&")]
        return f"And({', '.join(subs)})" if all(subs) else None
    if "||" in s:
        subs = [_dafny_bool_to_z3(p) for p in s.split("||")]
        return f"Or({', '.join(subs)})" if all(subs) else None
    # Handle chained comparisons like `lo <= r <= hi` -> `And(lo <= r, r <= hi)`
    chained = re.match(r"^([A-Za-z_]\w*|\d+)\s*(<=|<|>=|>)\s*([A-Za-z_]\w*)\s*(<=|<|>=|>)\s*([A-Za-z_]\w*|\d+)$", s)
    if chained:
        a, op1, b, op2, c = chained.groups()
        return f"And({a} {op1} {b}, {b} {op2} {c})"
    s = s.replace("true", "True").replace("false", "False")
    return s


def parse_dafny_method(source: str) -> Optional[DafnyMethodSpec]:
    """Extract a clean quantifier-free Dafny method and its requires/ensures clauses."""
    for m in _METHOD_RE.finditer(source):
        params = _parse_typed_vars(m.group("params"))
        rets = _parse_typed_vars(m.group("rets"))
        if params is None or not rets or len(rets) != 1:
            continue

        header_tail = source[m.end():]
        body_start = header_tail.find("{")
        if body_start == -1:
            continue
        spec_block = header_tail[:body_start]
        if any(tok in spec_block for tok in _UNSUPPORTED_TOKENS):
            continue
        requires = [
            line.strip()[len("requires"):].strip()
            for line in spec_block.splitlines()
            if line.strip().startswith("requires ")
        ]
        ensures = [
            line.strip()[len("ensures"):].strip()
            for line in spec_block.splitlines()
            if line.strip().startswith("ensures ")
        ]
        if not ensures:
            continue

        # Extract balanced method body
        depth = 0
        body_end = len(header_tail)
        for idx in range(body_start, len(header_tail)):
            ch = header_tail[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    body_end = idx
                    break
        body = header_tail[body_start + 1 : body_end]
        if any(tok in body for tok in _UNSUPPORTED_TOKENS):
            continue

        ret_name = rets[0][0]
        ret_m = re.search(r"\breturn\s+([^;]+);", body) or re.search(
            rf"\b{re.escape(ret_name)}\s*:=\s*([^;]+);", body
        )
        return_expr = ret_m.group(1).strip() if ret_m else None
        if not return_expr:
            continue

        return DafnyMethodSpec(
            name=m.group("name"),
            params=params,
            returns=rets,
            requires=requires,
            ensures=ensures,
            return_expr=return_expr,
        )
    return None


def build_z3_contract_counterexample(spec: DafnyMethodSpec, flawed_ret_expr: str) -> Optional[str]:
    """Build a standalone Z3 Python script proving `flawed_ret_expr` violates `spec.ensures`."""
    req_z3 = [_dafny_bool_to_z3(r) for r in spec.requires]
    ens_z3 = [_dafny_bool_to_z3(e) for e in spec.ensures]
    if any(x is None for x in req_z3) or any(x is None for x in ens_z3):
        return None

    ret_name, ret_type = spec.returns[0]
    decls = [f"{n} = {'Int' if t == 'int' else 'Bool'}('{n}')" for n, t in spec.params]
    lines = [
        "from z3 import Int, Bool, Solver, And, Or, Implies, Not, sat",
        *decls,
        f"{ret_name} = {flawed_ret_expr}",
        "s = Solver()",
    ]
    for r in req_z3:
        lines.append(f"s.add({r})")
    ens_conj = ens_z3[0] if len(ens_z3) == 1 else f"And({', '.join(ens_z3)})"
    lines.append(f"s.add(Not({ens_conj}))")
    # Expect unsat for valid implementation; flawed implementation makes Not(ensures) satisfiable (or vice versa)
    lines.append("assert s.check() != sat, 'Contract violated: counter-example found'")
    return "\n".join(lines)


def dafny_to_falsification_triple(
    triple_id: str,
    dafny_source: str,
    verify_in_sandbox: bool = True,
) -> Optional[FalsificationTriple]:
    """Translate a quantifier-free Dafny method into a Z3-backed FalsificationTriple."""
    spec = parse_dafny_method(dafny_source)
    if spec is None or not spec.return_expr:
        return None

    arg_list = ", ".join(n for n, _ in spec.params)
    py_ref = f"def {spec.name}({arg_list}):\n    return {spec.return_expr}"
    flawed_py = mutate_python_code(py_ref, "add_to_sub") or f"def {spec.name}({arg_list}):\n    return ({spec.return_expr}) + 1"
    flawed_ret = flawed_py.splitlines()[-1].replace("return", "", 1).strip()

    z3_probe = build_z3_contract_counterexample(spec, flawed_ret)
    if z3_probe is None:
        return None

    problem = (
        f"Formal specification for `{spec.name}({arg_list})`:\n"
        f"Preconditions: {'; '.join(spec.requires) or 'None'}\n"
        f"Postconditions: {'; '.join(spec.ensures)}"
    )

    if verify_in_sandbox:
        try:
            exec(compile(z3_probe, "<dafny_z3_probe>", "exec"), {})
            return None  # Contract was not violated
        except AssertionError as exc:
            failure_trace = f"AssertionError: {exc}" if str(exc) else "AssertionError: Contract violated"
        except Exception:
            return None
    else:
        failure_trace = "AssertionError: Contract violated: counter-example found"

    return FalsificationTriple(
        triple_id=triple_id,
        problem=problem,
        flawed_solution=flawed_py,
        minimal_counter_example=z3_probe,
        mutation_type="dafny_contract_violation",
        failure_trace=failure_trace,
    )
