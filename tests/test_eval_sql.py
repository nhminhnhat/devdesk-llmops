"""Offline unit tests for SQLite execution evaluator (`backend/evals/eval_sql.py`)."""

import json
import sqlite3
import time
from typing import Any

import pytest

from backend.evals.eval_sql import (
    SQLEvalResult,
    evaluate_sql_sample,
    execute_sql_in_memory,
    normalize_rows,
    summarize_sql_results,
)


def _sql_json(
    sql: str, tables: list[str] | None = None, read_only: bool = True, **extra: Any
) -> str:
    payload: dict[str, Any] = {
        "sql": sql,
        "tables_used": tables if tables is not None else ["items"],
        "is_read_only": read_only,
        **extra,
    }
    return json.dumps(payload)


def test_evaluate_sql_rejects_contract_violations() -> None:
    """Markdown fences, extra keys, and forged read-only flags must fail before SQLite runs."""
    sample = {
        "id": 1,
        "sql_context": "CREATE TABLE items (id INT);",
        "gold_sql": "SELECT id FROM items;",
    }
    bad_outputs = [
        '```json\n{"sql": "SELECT 1", "tables_used": [], "is_read_only": true}\n```',
        _sql_json("SELECT id FROM items", explanation="extra"),
        _sql_json("DROP TABLE items;", read_only=True),
    ]
    for raw in bad_outputs:
        res = evaluate_sql_sample(sample, raw)
        assert res.json_valid is False
        assert res.exec_ok is False
        assert res.exec_match is False
        assert res.error_type == "invalid_json"


def test_execute_sql_in_memory_isolation_and_single_statement() -> None:
    """Each call must isolate `:memory:` schemas and reject chained SQL statements."""
    rows_a = execute_sql_in_memory(
        "CREATE TABLE sales (id INT); INSERT INTO sales VALUES (10);",
        "SELECT id FROM sales;",
    )
    rows_b = execute_sql_in_memory(
        "CREATE TABLE sales (id INT, price REAL); INSERT INTO sales VALUES (1, 9.5);",
        "SELECT price FROM sales;",
    )
    assert rows_a == [(10,)]
    assert rows_b == [(9.5,)]

    with pytest.raises(sqlite3.ProgrammingError):
        execute_sql_in_memory(
            "CREATE TABLE items (id INT);",
            "SELECT * FROM items; DROP TABLE items;",
        )


def test_evaluate_sql_catches_sqlite_error_and_recursive_timeout() -> None:
    """Unknown columns and infinite recursive queries must return `sqlite_error` quickly."""
    sample = {
        "id": 2,
        "sql_context": "CREATE TABLE items (id INT);",
        "gold_sql": "SELECT id FROM items;",
    }
    bad_col = evaluate_sql_sample(sample, _sql_json("SELECT missing_col FROM items"))
    assert bad_col.json_valid is True
    assert bad_col.exec_ok is False
    assert bad_col.exec_match is False
    assert bad_col.error_type == "sqlite_error"

    cte_sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT * FROM c"
    t0 = time.monotonic()
    timeout_res = evaluate_sql_sample(sample, _sql_json(cte_sql, tables=[]), timeout_sec=0.05)
    assert time.monotonic() - t0 < 1.0
    assert timeout_res.json_valid is True
    assert timeout_res.exec_ok is False
    assert timeout_res.error_type == "sqlite_error"


def test_normalize_rows_handles_null_float_and_multiset() -> None:
    """Normalization must avoid NULL TypeError, float precision drift, and ORDER BY confusion."""
    mixed = [(None, "Europe"), (0.5, "Asia")]
    normalized = normalize_rows(mixed, ordered=False)
    assert normalized[0][0] == (0, "")

    assert normalize_rows([(1, 0.8880000000000001)], ordered=False) == normalize_rows(
        [(1.0, 0.888)], ordered=False
    )

    a, b = [("SpaceX", 2), ("Blue Origin", 1)], [("Blue Origin", 1), ("SpaceX", 2)]
    assert normalize_rows(a, ordered=False) == normalize_rows(b, ordered=False)
    assert normalize_rows(a, ordered=True) != normalize_rows(b, ordered=True)


def test_evaluate_sql_semantic_equivalence_without_order_by() -> None:
    """Harmless aliases and extra ORDER BY should still pass when gold_sql has no ORDER BY."""
    sample = {
        "id": 3,
        "sql_context": (
            "CREATE TABLE Accidents (provider TEXT); "
            "INSERT INTO Accidents VALUES ('SpaceX'), ('Blue Origin'), ('SpaceX');"
        ),
        "gold_sql": "SELECT provider, COUNT(*) FROM Accidents GROUP BY provider;",
    }
    pred = _sql_json(
        "SELECT provider, COUNT(*) AS total FROM Accidents "
        "GROUP BY provider ORDER BY provider DESC",
        tables=["Accidents"],
    )
    res = evaluate_sql_sample(sample, pred, output_tokens=24)
    assert res.json_valid is True
    assert res.exec_ok is True
    assert res.exec_match is True
    assert res.error_type is None


def test_evaluate_sql_enforces_order_when_gold_has_order_by() -> None:
    """Reversed row order must fail when `gold_sql` specifies `ORDER BY`."""
    sample = {
        "id": 4,
        "sql_context": (
            "CREATE TABLE scores (name TEXT, val INT); "
            "INSERT INTO scores VALUES ('a', 10), ('b', 30), ('c', 20);"
        ),
        "gold_sql": "SELECT name, val FROM scores ORDER BY val DESC LIMIT 2;",
    }
    wrong_order = _sql_json(
        "SELECT name, val FROM scores WHERE val >= 20 ORDER BY val ASC LIMIT 2",
        tables=["scores"],
    )
    res = evaluate_sql_sample(sample, wrong_order)
    assert res.json_valid is True
    assert res.exec_ok is True
    assert res.exec_match is False
    assert res.error_type == "wrong_result"


def test_summarize_sql_results_empty_and_mixed() -> None:
    """Summary handles empty inputs safely and aggregates compliance, EX%, tokens, and errors."""
    empty = summarize_sql_results([])
    assert empty == {
        "total": 0,
        "json_compliance_pct": 0.0,
        "sqlite_exec_ok_pct": 0.0,
        "sqlite_ex_pct": 0.0,
        "avg_output_chars": 0.0,
        "avg_output_tokens": None,
        "error_breakdown": {},
    }

    mixed = [
        SQLEvalResult(1, True, True, True, None, output_chars=40, output_tokens=10),
        SQLEvalResult(2, True, True, False, "wrong_result", output_chars=60, output_tokens=20),
        SQLEvalResult(3, True, False, False, "sqlite_error", output_chars=50, output_tokens=None),
        SQLEvalResult(4, False, False, False, "invalid_json", output_chars=50, output_tokens=30),
    ]
    summary = summarize_sql_results(mixed)
    assert summary["total"] == 4
    assert summary["json_compliance_pct"] == 75.0
    assert summary["sqlite_exec_ok_pct"] == 50.0
    assert summary["sqlite_ex_pct"] == 25.0
    assert summary["avg_output_chars"] == 50.0
    assert summary["avg_output_tokens"] == 20.0
    assert summary["error_breakdown"] == {
        "wrong_result": 1,
        "sqlite_error": 1,
        "invalid_json": 1,
    }
