"""Offline SQLite execution evaluator (EX%) for generated SQL responses."""

import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from backend.models.contracts import SQLResponse

ORDER_BY_PATTERN = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


@dataclass(frozen=True)
class SQLEvalResult:
    """Per-sample execution evaluation result for a SQL prediction."""

    sample_id: Any
    json_valid: bool
    exec_ok: bool
    exec_match: bool
    error_type: str | None
    error_detail: str | None = None
    output_chars: int = 0
    output_tokens: int | None = None


def _normalize_cell(value: Any) -> tuple[int, Any]:
    # Prefix a type rank so Python sorted() never raises TypeError when mixing NULL and scalars.
    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, float(int(value)))
    if isinstance(value, (int, float)):
        # Round floats and unify int/float so AVG()/SUM() precision noise never causes false fails.
        return (1, round(float(value), 6))
    if isinstance(value, str):
        return (2, value.strip())
    return (3, str(value))


def normalize_rows(
    rows: list[tuple[Any, ...]], ordered: bool
) -> list[tuple[tuple[int, Any], ...]]:
    """Normalize SQLite result rows; sort as a multiset unless ORDER BY is significant."""
    normalized = [tuple(_normalize_cell(cell) for cell in row) for row in rows]
    # Sort into a canonical multiset unless gold_sql explicitly fixes row order with ORDER BY.
    return normalized if ordered else sorted(normalized)


def execute_sql_in_memory(
    sql_context: str, sql: str, timeout_sec: float = 2.0
) -> list[tuple[Any, ...]]:
    """Create a fresh :memory: SQLite DB, seed `sql_context`, and run `sql` with timeout."""
    # Isolate each execution in RAM so table names never collide and SSD stays untouched.
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(sql_context)
        # Guard only the target query so schema seeding never consumes the query budget.
        deadline = time.monotonic() + timeout_sec
        conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 1000)
        # Use execute() instead of executescript() so SQLite rejects chained `; DROP` statements.
        cursor = conn.execute(sql)
        return cursor.fetchall()
    finally:
        conn.close()


def _fail_result(
    sample_id: Any, error_type: str, detail: str, json_valid: bool, chars: int, tokens: int | None
) -> SQLEvalResult:
    return SQLEvalResult(
        sample_id=sample_id,
        json_valid=json_valid,
        exec_ok=False,
        exec_match=False,
        error_type=error_type,
        error_detail=detail,
        output_chars=chars,
        output_tokens=tokens,
    )


def evaluate_sql_sample(
    sample: dict[str, Any],
    raw_output: str,
    output_tokens: int | None = None,
    timeout_sec: float = 2.0,
) -> SQLEvalResult:
    """Validate strict JSON contract and compare SQLite execution results against `gold_sql`."""
    sample_id, output_chars = sample.get("id"), len(raw_output)
    # Reject invalid JSON, markdown fences, extra keys, or forged is_read_only before SQLite runs.
    try:
        parsed = SQLResponse.model_validate_json(raw_output)
    except ValidationError as exc:
        return _fail_result(sample_id, "invalid_json", str(exc), False, output_chars, output_tokens)

    sql_context, gold_sql = sample["sql_context"], sample["gold_sql"]
    # Execute gold and prediction in two separate DBs so neither can mutate the other's state.
    gold_rows = execute_sql_in_memory(sql_context, gold_sql, timeout_sec=timeout_sec)
    try:
        pred_rows = execute_sql_in_memory(sql_context, parsed.sql, timeout_sec=timeout_sec)
    except sqlite3.Error as exc:
        return _fail_result(sample_id, "sqlite_error", str(exc), True, output_chars, output_tokens)

    # Infer order sensitivity from gold_sql rather than pred_sql (model may add harmless ORDER BY).
    ordered = bool(ORDER_BY_PATTERN.search(gold_sql))
    matched = normalize_rows(pred_rows, ordered=ordered) == normalize_rows(
        gold_rows, ordered=ordered
    )
    return SQLEvalResult(
        sample_id=sample_id,
        json_valid=True,
        exec_ok=True,
        exec_match=matched,
        error_type=None if matched else "wrong_result",
        output_chars=output_chars,
        output_tokens=output_tokens,
    )


def summarize_sql_results(results: list[SQLEvalResult]) -> dict[str, Any]:
    """Aggregate JSON compliance, SQLite execution accuracy (EX%), and error counts."""
    total = len(results)
    # Guard empty result lists against ZeroDivisionError in smoke/edge runs.
    if total == 0:
        return {
            "total": 0,
            "json_compliance_pct": 0.0,
            "sqlite_exec_ok_pct": 0.0,
            "sqlite_ex_pct": 0.0,
            "avg_output_chars": 0.0,
            "avg_output_tokens": None,
            "error_breakdown": {},
        }
    tokens = [r.output_tokens for r in results if r.output_tokens is not None]
    avg_tokens = round(sum(tokens) / len(tokens), 2) if tokens else None
    return {
        "total": total,
        "json_compliance_pct": round(100.0 * sum(r.json_valid for r in results) / total, 2),
        "sqlite_exec_ok_pct": round(100.0 * sum(r.exec_ok for r in results) / total, 2),
        "sqlite_ex_pct": round(100.0 * sum(r.exec_match for r in results) / total, 2),
        "avg_output_chars": round(sum(r.output_chars for r in results) / total, 2),
        "avg_output_tokens": avg_tokens,
        "error_breakdown": dict(Counter(r.error_type for r in results if r.error_type)),
    }
