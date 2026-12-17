"""Offline Python execution evaluator (MBPP Base & MBPP+ Pass@1) using subprocess isolation."""

import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from backend.models.contracts import PythonResponse

PASS_SENTINEL = "__DEVDESK_EVAL_PASSED__"


@dataclass(frozen=True)
class PythonEvalResult:
    """Per-task execution evaluation result for a generated Python solution."""

    task_id: Any
    json_valid: bool
    base_pass: bool
    plus_pass: bool
    error_type: str | None
    error_detail: str | None = None
    output_chars: int = 0
    output_tokens: int | None = None


def build_sandbox_script(code: str, test_imports: list[str], test_code: str) -> str:
    """Assemble an isolated runnable Python test script with sentinel marker."""
    imports_block = "\n".join(imp.strip() for imp in test_imports if imp.strip())
    parts = [part for part in (imports_block, code.strip(), test_code.strip()) if part]
    parts.append(f"print({PASS_SENTINEL!r})")
    return "\n\n".join(parts) + "\n"


def run_python_in_sandbox(
    script: str, timeout_sec: float = 5.0
) -> tuple[bool, str | None, str | None]:
    """Execute a Python test script via stdin in an isolated subprocess with timeout."""
    try:
        # Use `-I` to isolate sys.path/env and pipe via stdin `-` to bypass Linux 128KB MAX_ARG.
        proc = subprocess.run(
            [sys.executable, "-I", "-"],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout", f"Timed out after {timeout_sec}s"

    if proc.returncode == 0 and PASS_SENTINEL in proc.stdout:
        return True, None, None
    # Guard against `sys.exit(0)` inside generated code bypassing downstream assertions.
    if proc.returncode == 0:
        return False, "runtime_error", "Exited early before passing all assertions."

    stderr_tail = proc.stderr.strip()[-400:]
    err_type = "assertion_error" if "AssertionError" in proc.stderr else "runtime_error"
    return False, err_type, stderr_tail


def _fail_result(
    task_id: Any, err: str | None, detail: str | None, json_ok: bool, chars: int, tokens: int | None
) -> PythonEvalResult:
    return PythonEvalResult(task_id, json_ok, False, False, err, detail, chars, tokens)


def evaluate_python_sample(
    sample: dict[str, Any],
    raw_output: str,
    output_tokens: int | None = None,
    timeout_sec: float = 5.0,
) -> PythonEvalResult:
    """Validate strict JSON/AST contract, then grade MBPP Base and MBPP+ assertions."""
    task_id, chars = sample.get("task_id"), len(raw_output)
    # Enforce JSON schema + ast.parse() before spawning any subprocess.
    try:
        parsed = PythonResponse.model_validate_json(raw_output)
    except ValidationError as exc:
        return _fail_result(task_id, "invalid_json", str(exc), False, chars, output_tokens)

    test_imports = list(sample.get("test_imports") or [])
    base_code = "\n".join(sample.get("test_list") or [])
    base_ok, base_err, base_detail = run_python_in_sandbox(
        build_sandbox_script(parsed.code, test_imports, base_code), timeout_sec=timeout_sec
    )
    if not base_ok:
        # Skip heavy 35x MBPP+ suite when the 3 base assertions already fail.
        return _fail_result(task_id, base_err, base_detail, True, chars, output_tokens)

    plus_code = (sample.get("plus_test_code") or "").strip()
    if not plus_code:
        return PythonEvalResult(task_id, True, True, True, None, None, chars, output_tokens)

    plus_ok, plus_err, plus_detail = run_python_in_sandbox(
        build_sandbox_script(parsed.code, test_imports, plus_code), timeout_sec=timeout_sec
    )
    return PythonEvalResult(
        task_id=task_id,
        json_valid=True,
        base_pass=True,
        plus_pass=plus_ok,
        error_type=None if plus_ok else plus_err,
        error_detail=plus_detail,
        output_chars=chars,
        output_tokens=output_tokens,
    )


def summarize_python_results(results: list[PythonEvalResult]) -> dict[str, Any]:
    """Aggregate JSON compliance, MBPP Base Pass@1, MBPP+ Pass@1, and error counts."""
    total = len(results)
    # Guard empty result lists against ZeroDivisionError in smoke/edge runs.
    if total == 0:
        return {
            "total": 0,
            "json_compliance_pct": 0.0,
            "mbpp_base_pass1_pct": 0.0,
            "mbpp_plus_pass1_pct": 0.0,
            "avg_output_chars": 0.0,
            "avg_output_tokens": None,
            "error_breakdown": {},
        }
    tokens = [r.output_tokens for r in results if r.output_tokens is not None]
    avg_tokens = round(sum(tokens) / len(tokens), 2) if tokens else None
    return {
        "total": total,
        "json_compliance_pct": round(100.0 * sum(r.json_valid for r in results) / total, 2),
        "mbpp_base_pass1_pct": round(100.0 * sum(r.base_pass for r in results) / total, 2),
        "mbpp_plus_pass1_pct": round(100.0 * sum(r.plus_pass for r in results) / total, 2),
        "avg_output_chars": round(sum(r.output_chars for r in results) / total, 2),
        "avg_output_tokens": avg_tokens,
        "error_breakdown": dict(Counter(r.error_type for r in results if r.error_type)),
    }
