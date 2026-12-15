"""Offline unit tests for strict JSON output contracts in `backend/models/contracts.py`.

Runs in < 1s without GPU/Redis to verify:
1. Whitespace normalization, deduplication, and defaults.
2. Schema lockdown (`additionalProperties=False` for vLLM xgrammar) and extra-key rejection.
3. Consistency between `is_read_only` and SQL query semantics.
4. Static Python syntax validation via `ast.parse()` (without rejecting `# inline comments`).
"""

import json

import pytest
from pydantic import ValidationError

from backend.models.contracts import PythonResponse, SQLResponse


def test_sql_response_valid_and_normalizes() -> None:
    """Valid SQL payload strips whitespace, deduplicates tables, and defaults `tables_used`."""
    raw = json.dumps(
        {
            "sql": "  SELECT id FROM orders  ",
            "tables_used": [" orders ", "", "  customers  ", "orders"],
            "is_read_only": True,
        }
    )
    parsed = SQLResponse.model_validate_json(raw)
    assert parsed.sql == "SELECT id FROM orders"
    assert parsed.tables_used == ["orders", "customers"]
    assert parsed.is_read_only is True

    minimal = SQLResponse.model_validate_json(
        json.dumps({"sql": "SELECT 1", "is_read_only": True})
    )
    assert minimal.tables_used == []


def test_sql_response_read_only_consistency() -> None:
    """Reject contradictory read-only claims while permitting safe column names like created_at."""
    with pytest.raises(ValidationError, match="write/DDL keywords"):
        SQLResponse.model_validate_json(
            json.dumps({"sql": "DROP TABLE users;", "tables_used": ["users"], "is_read_only": True})
        )

    with pytest.raises(ValidationError, match="single statement"):
        SQLResponse.model_validate_json(
            json.dumps({"sql": "SELECT 1; SELECT 2;", "is_read_only": True})
        )

    safe_col = SQLResponse.model_validate_json(
        json.dumps({"sql": "SELECT created_at FROM logs;", "is_read_only": True})
    )
    assert safe_col.is_read_only is True

    write_ok = SQLResponse.model_validate_json(
        json.dumps({"sql": "DELETE FROM users WHERE id = 1;", "is_read_only": False})
    )
    assert write_ok.is_read_only is False


def test_sql_response_rejects_blank_sql() -> None:
    """Reject whitespace-only SQL queries."""
    with pytest.raises(ValidationError, match="SQL query must not be empty"):
        SQLResponse.model_validate_json(json.dumps({"sql": "   \n ", "is_read_only": True}))


def test_sql_response_forbids_extra_fields_and_locks_json_schema() -> None:
    """Ensure extra keys are disallowed in both generated JSON Schema and runtime parsing."""
    # Layer 1 (Serving): vLLM xgrammar enforces strict decoding via additionalProperties=False.
    assert SQLResponse.model_json_schema()["additionalProperties"] is False
    # Layer 2 (Runtime): unexpected keys such as `explanation` fail immediately.
    with pytest.raises(ValidationError):
        SQLResponse.model_validate_json(
            json.dumps({"sql": "SELECT 1", "is_read_only": True, "explanation": "extra"})
        )


def test_python_response_valid_with_inline_comment() -> None:
    """Valid Python code with inline comments passes `ast.parse()` and trims outer whitespace."""
    raw = json.dumps(
        {
            "code": "  # Add two integers\ndef add(a: int, b: int) -> int:\n    return a + b  ",
            "summary": "  Returns the sum of two integers. ",
        }
    )
    parsed = PythonResponse.model_validate_json(raw)
    assert parsed.code.startswith("# Add two integers")
    assert parsed.summary == "Returns the sum of two integers."


def test_python_response_rejects_blank_code() -> None:
    """Reject empty or whitespace-only Python code snippets."""
    with pytest.raises(ValidationError):
        PythonResponse.model_validate_json(json.dumps({"code": "   ", "summary": "Empty code"}))


def test_python_response_allows_empty_or_omitted_summary() -> None:
    """Allow omitted or whitespace summaries when upstream datasets provide raw code only."""
    omitted = PythonResponse.model_validate_json(json.dumps({"code": "x = 1"}))
    assert omitted.summary == ""

    blank = PythonResponse.model_validate_json(json.dumps({"code": "x = 1", "summary": "   "}))
    assert blank.summary == ""


def test_python_response_rejects_syntax_error_and_locks_json_schema() -> None:
    """Verify `ast.parse()` catches SyntaxError statically and extra fields remain forbidden."""
    assert PythonResponse.model_json_schema()["additionalProperties"] is False
    bad_code = "def add(a, b)\n    return a + b"
    with pytest.raises(ValidationError, match="Invalid Python syntax"):
        PythonResponse.model_validate_json(
            json.dumps({"code": bad_code, "summary": "Missing colon"})
        )
