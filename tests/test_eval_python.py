"""Offline unit tests for Python execution evaluator (`backend/evals/eval_python.py`)."""

import json
import time
from typing import Any

from backend.evals.eval_python import (
    PythonEvalResult,
    build_sandbox_script,
    evaluate_python_sample,
    run_python_in_sandbox,
    summarize_python_results,
)


def _py_json(code: str, summary: str = "Solution.", **extra: Any) -> str:
    return json.dumps({"code": code, "summary": summary, **extra})


def test_evaluate_python_rejects_contract_and_syntax_errors() -> None:
    """Markdown fences, extra keys, and syntax errors must fail before spawning subprocesses."""
    sample = {
        "task_id": 1,
        "test_imports": [],
        "test_list": ["assert add(1, 2) == 3"],
        "plus_test_code": "assert add(-1, 1) == 0",
    }
    bad_outputs = [
        '```json\n{"code": "def add(a, b): return a + b", "summary": "Add"}\n```',
        _py_json("def add(a, b): return a + b", extra_key="forbidden"),
        _py_json("def add(a, b:\n    return a + b"),
    ]
    for raw in bad_outputs:
        res = evaluate_python_sample(sample, raw)
        assert res.json_valid is False
        assert res.base_pass is False
        assert res.plus_pass is False
        assert res.error_type == "invalid_json"


def test_evaluate_python_passes_base_and_plus_with_test_imports() -> None:
    """Valid code with required `test_imports` must pass both MBPP Base and MBPP+."""
    sample = {
        "task_id": 2,
        "test_imports": ["import math"],
        "test_list": ["assert circle_area(1) == math.pi"],
        "plus_test_code": "assert abs(circle_area(2) - 4 * math.pi) < 1e-9",
    }
    raw = _py_json("import math\ndef circle_area(r):\n    return math.pi * r * r")
    res = evaluate_python_sample(sample, raw, output_tokens=30)
    assert res.json_valid is True
    assert res.base_pass is True
    assert res.plus_pass is True
    assert res.error_type is None


def test_evaluate_python_passes_base_but_fails_plus_edge_case() -> None:
    """Code passing base asserts but failing adversarial edge checks must fail MBPP+ only."""
    sample = {
        "task_id": 3,
        "test_imports": [],
        "test_list": ["assert safe_div(6, 2) == 3"],
        "plus_test_code": "assert safe_div(5, 0) == 0",
    }
    raw = _py_json("def safe_div(a, b):\n    return a / b")
    res = evaluate_python_sample(sample, raw)
    assert res.json_valid is True
    assert res.base_pass is True
    assert res.plus_pass is False
    assert res.error_type == "runtime_error"


def test_evaluate_python_skips_plus_when_base_fails() -> None:
    """Failing MBPP Base assertions must short-circuit without running heavy `plus_test_code`."""
    sample = {
        "task_id": 4,
        "test_imports": [],
        "test_list": ["assert inc(1) == 2"],
        "plus_test_code": "while True:\n    pass",
    }
    res = evaluate_python_sample(sample, _py_json("def inc(x):\n    return x"), timeout_sec=0.5)
    assert res.json_valid is True
    assert res.base_pass is False
    assert res.plus_pass is False
    assert res.error_type == "assertion_error"


def test_run_python_in_sandbox_catches_timeout_runtime_and_sys_exit_zero() -> None:
    """Sandbox must abort infinite loops, report runtime errors, and block `sys.exit(0)`."""
    t0 = time.monotonic()
    ok_t, err_t, _ = run_python_in_sandbox("while True:\n    pass\n", timeout_sec=0.2)
    assert time.monotonic() - t0 < 1.5
    assert (ok_t, err_t) == (False, "timeout")

    ok_r, err_r, _ = run_python_in_sandbox(
        build_sandbox_script("x = 1 / 0", [], "assert True"), timeout_sec=2.0
    )
    assert (ok_r, err_r) == (False, "runtime_error")

    # Early sys.exit(0) exits with code 0 before reaching PASS_SENTINEL and must still fail.
    bypass = build_sandbox_script("import sys\nsys.exit(0)", [], "assert False")
    ok_e, err_e, _ = run_python_in_sandbox(bypass, timeout_sec=2.0)
    assert (ok_e, err_e) == (False, "runtime_error")


def test_run_python_in_sandbox_handles_large_script_above_128kb() -> None:
    """Stdin piping must run scripts larger than Linux's 128KB MAX_ARG_STRLEN."""
    big_padding = "# " + ("x" * 160_000)
    script = build_sandbox_script(
        "def square(n):\n    return n * n", [], f"{big_padding}\nassert square(9) == 81"
    )
    ok, err, detail = run_python_in_sandbox(script, timeout_sec=3.0)
    assert (ok, err, detail) == (True, None, None)


def test_summarize_python_results_empty_and_mixed() -> None:
    """Summary handles empty lists safely and aggregates Base, Plus, tokens, and errors."""
    assert summarize_python_results([]) == {
        "total": 0,
        "json_compliance_pct": 0.0,
        "mbpp_base_pass1_pct": 0.0,
        "mbpp_plus_pass1_pct": 0.0,
        "avg_output_chars": 0.0,
        "avg_output_tokens": None,
        "error_breakdown": {},
    }

    mixed = [
        PythonEvalResult(1, True, True, True, None, output_chars=80, output_tokens=20),
        PythonEvalResult(
            2, True, True, False, "assertion_error", output_chars=100, output_tokens=30
        ),
        PythonEvalResult(3, True, False, False, "timeout", output_chars=120, output_tokens=None),
        PythonEvalResult(
            4, False, False, False, "invalid_json", output_chars=100, output_tokens=40
        ),
    ]
    summary = summarize_python_results(mixed)
    assert summary["total"] == 4
    assert summary["json_compliance_pct"] == 75.0
    assert summary["mbpp_base_pass1_pct"] == 50.0
    assert summary["mbpp_plus_pass1_pct"] == 25.0
    assert summary["avg_output_chars"] == 100.0
    assert summary["avg_output_tokens"] == 30.0
    assert summary["error_breakdown"] == {
        "assertion_error": 1,
        "timeout": 1,
        "invalid_json": 1,
    }
