"""Offline unit tests for `backend/core/guardrails.py` SQL and Python safety policies."""

import pytest

from backend.core.guardrails import (
    apply_guardrails,
    find_dangerous_python_pattern,
    find_forbidden_sql_keyword,
    validate_python_response,
    validate_sql_response,
)
from backend.models.contracts import PythonResponse, SQLResponse


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE users;",
        "DELETE FROM users WHERE id = 1;",
        "UPDATE users SET role = 'admin';",
        "INSERT INTO users(name) VALUES ('a');",
        "ALTER TABLE users ADD COLUMN x INT;",
        "PRAGMA table_info(users);",
        "ATTACH DATABASE 'evil.db' AS evil;",
        "WITH d AS (DELETE FROM users) SELECT * FROM d;",
    ],
)
def test_sql_guardrail_blocks_write_and_ddl_even_when_marked_false(sql: str) -> None:
    """Block destructive SQL even if the LLM honestly sets is_read_only=False."""
    resp = SQLResponse(sql=sql, tables_used=["users"], is_read_only=False)
    _, report = validate_sql_response(resp)
    assert report.passed is False
    assert report.blocked_reason is not None


def test_sql_guardrail_blocks_multi_statement_and_comment_bypass() -> None:
    """Catch chained statements even when disguised with inline comments."""
    resp = SQLResponse(sql="SELECT /* safe */ 1; DROP TABLE users;", is_read_only=False)
    _, report = validate_sql_response(resp)
    assert report.passed is False
    assert report.blocked_reason == "Multi-statement SQL is not allowed."


def test_sql_guardrail_allows_keywords_inside_strings_and_comments() -> None:
    """Avoid regex false positives when write words appear inside string literals or comments."""
    q = "SELECT /* DROP TABLE */ id FROM logs WHERE action = 'DELETE'"
    assert find_forbidden_sql_keyword(q) is None
    resp = SQLResponse(sql=q, tables_used=["logs"], is_read_only=True)
    out, report = validate_sql_response(resp, default_row_limit=1000)
    assert report.passed is True
    assert report.rewritten is True
    assert out.sql.endswith("LIMIT 1000")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM users",
        "SELECT * FROM users;",
        "SELECT dept, COUNT(*) FROM emp GROUP BY dept",
        "SELECT name, COUNT(*) OVER () FROM users",
        "WITH top_u AS (SELECT id FROM users LIMIT 5) SELECT * FROM top_u",
    ],
)
def test_sql_guardrail_appends_limit_1000_to_unbounded_queries(sql: str) -> None:
    """Auto-cap unbounded reads, GROUP BY, window queries, and CTEs without outer LIMIT."""
    resp = SQLResponse(sql=sql, is_read_only=True)
    out, report = validate_sql_response(resp, default_row_limit=1000)
    assert report.passed is True
    assert report.rewritten is True
    assert out.sql.endswith("LIMIT 1000")
    assert not out.sql.endswith("; LIMIT 1000")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM users LIMIT 10",
        "SELECT COUNT(*) FROM users",
        "SELECT SUM(amount) AS total, AVG(price) FROM orders",
        "EXPLAIN SELECT * FROM users",
    ],
)
def test_sql_guardrail_skips_limit_when_unneeded(sql: str) -> None:
    """Do not rewrite queries that already limit rows, compute single-row aggregates, or EXPLAIN."""
    resp = SQLResponse(sql=sql, is_read_only=True)
    out, report = validate_sql_response(resp, default_row_limit=1000)
    assert report.passed is True
    assert report.rewritten is False
    assert out.sql == sql


def test_sql_guardrail_respects_disabled_row_limit() -> None:
    """Setting default_row_limit=0 disables LIMIT auto-append cleanly."""
    resp = SQLResponse(sql="SELECT * FROM users", is_read_only=True)
    out, report = validate_sql_response(resp, default_row_limit=0)
    assert report.passed is True and report.rewritten is False
    assert out.sql == "SELECT * FROM users"


def test_python_guardrail_passes_safe_code_and_blocks_dangerous_ast() -> None:
    """Permit standard safe Python functions while catching dangerous builtins/imports/aliases."""
    safe = PythonResponse(
        code="import math\ndef area(r: float) -> float:\n    return math.pi * r * r",
        summary="Computes circle area.",
    )
    _, ok_report = validate_python_response(safe)
    assert ok_report.passed is True

    dangerous_cases = [
        "eval('1+1')",
        "exec('x=1')",
        "import subprocess\nsubprocess.run(['ls'])",
        "import os as _os\n_os.system('rm -rf /')",
        "from shutil import rmtree\nrmtree('/tmp/x')",
    ]
    for snippet in dangerous_cases:
        assert find_dangerous_python_pattern(snippet) is not None
        _, bad_report = validate_python_response(PythonResponse(code=snippet))
        assert bad_report.passed is False
        assert bad_report.blocked_reason is not None


def test_apply_guardrails_rejects_mismatched_route_payload() -> None:
    """Fail explicitly when dispatcher receives a mismatched route and payload type."""
    with pytest.raises(ValueError, match="Mismatched route"):
        apply_guardrails("sql_copilot", PythonResponse(code="x = 1"))
