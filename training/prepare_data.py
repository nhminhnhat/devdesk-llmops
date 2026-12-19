"""Build cleaned interim and prompt-rendered processed datasets for SQL and Python skills.

Inputs & Dependencies:
    - HuggingFace datasets: `gretelai/synthetic_text_to_sql`, `nvidia/OpenCodeInstruct`,
      and `evalplus/mbppplus`.
    - Prompt templates: `configs/prompts.yaml`.
    - Output contracts: `backend.models.contracts` (`SQLResponse`, `PythonResponse`).

Outputs:
    - `data/interim/{sql,python}/*.jsonl`: validated, prompt-free records.
    - `data/processed/{sql,python}/*.jsonl`: chat-formatted records for training and evaluation.

Usage:
    uv run python -m training.prepare_data --mode smoke --stage all
    uv run python -m training.prepare_data --stage processed
    uv run python -m training.prepare_data --mode full --stage all
"""

import argparse
import ast
import json
import random
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from datasets import load_dataset
from dotenv import load_dotenv
from pydantic import ValidationError

from backend.core.guardrails import WRITE_SQL_PATTERN
from backend.models.contracts import PythonResponse, SQLResponse

DEFAULT_PROMPTS_PATH = Path("configs/prompts.yaml")

# Collapse 8 raw complexity labels into 5 balanced strata since CTE/set-op counts are tiny.
COMPLEXITY_BUCKET_MAP: dict[str, str] = {
    "basic SQL": "basic",
    "single join": "join",
    "multiple_joins": "join",
    "aggregation": "aggregation",
    "subqueries": "subquery",
    "window functions": "window_advanced",
    "CTEs": "window_advanced",
    "set operations": "window_advanced",
}

CREATE_TABLE_PATTERN = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"'\[]?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
FROM_JOIN_PATTERN = re.compile(
    r"\b(?:FROM|JOIN)\s+[`\"'\[]?([A-Za-z_][A-Za-z0-9_]*)",
    re.IGNORECASE,
)
PY_FENCE_PATTERN = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def load_prompt_config(path: Path = DEFAULT_PROMPTS_PATH) -> dict[str, Any]:
    """Load `configs/prompts.yaml` (Single Source of Truth for train, eval, and serving)."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def render_system_prompt(skill_cfg: dict[str, Any]) -> str:
    """Assemble the 5-block system prompt (ROLE/CONTEXT/RULES/FORBID/OUTPUT_SCHEMA)."""
    rules_block = "\n".join(f"- {rule}" for rule in skill_cfg["rules"])
    forbid_block = "\n".join(f"- {item}" for item in skill_cfg["forbid"])
    return (
        f"[ROLE]\n{skill_cfg['role'].strip()}\n\n"
        f"[CONTEXT]\n{skill_cfg['context'].strip()}\n\n"
        f"[RULES]\n{rules_block}\n\n"
        f"[FORBID]\n{forbid_block}\n\n"
        f"[OUTPUT_SCHEMA]\n{skill_cfg['output_schema'].strip()}"
    )


def is_sql_read_only(sql: str) -> bool:
    """Return True only when the SQL query is read-only and free of write/DDL keywords."""
    cleaned = re.sub(r"--[^\n]*", "", sql).strip()
    if not cleaned:
        return False
    first_word = cleaned.split(None, 1)[0].upper()
    if first_word not in {"SELECT", "WITH", "EXPLAIN"}:
        return False
    return WRITE_SQL_PATTERN.search(cleaned) is None


def extract_tables_used(sql: str, sql_context: str) -> list[str]:
    """Extract referenced table names by matching schema tables and FROM/JOIN clauses."""
    schema_tables = CREATE_TABLE_PATTERN.findall(sql_context)
    used = [
        tbl
        for tbl in dict.fromkeys(schema_tables)
        if re.search(rf"\b{re.escape(tbl)}\b", sql, re.IGNORECASE)
    ]
    if used:
        return used
    return list(dict.fromkeys(FROM_JOIN_PATTERN.findall(sql)))


def can_execute_in_sqlite(sql_context: str, sql: str) -> bool:
    """Verify SQL executes cleanly in an isolated in-memory SQLite DB to filter dialect errors."""
    # Fresh :memory: DB per sample isolates CREATE TABLE schemas and avoids disk/SSD churn.
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(sql_context)
        cursor = conn.execute(sql)
        cursor.fetchall()
        return True
    except sqlite3.Error:
        return False
    finally:
        conn.close()


def extract_top_level_func_names(code: str) -> set[str]:
    """Parse Python AST safely without executing code to extract top-level function names."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return set()
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "main"
    }


def extract_first_unit_test(raw_unit_tests: Any) -> str | None:
    """Extract the first concise single-line `assert` statement from `unit_tests` if present."""
    if isinstance(raw_unit_tests, str):
        try:
            parsed = json.loads(raw_unit_tests)
        except json.JSONDecodeError:
            return None
    elif isinstance(raw_unit_tests, list):
        parsed = raw_unit_tests
    else:
        return None
    if not isinstance(parsed, list):
        return None
    for item in parsed:
        if isinstance(item, str):
            line = item.strip()
            if line.startswith("assert ") and "\n" not in line and len(line) <= 200:
                return line
    return None


def extract_python_code_and_summary(problem: str, solution: str) -> tuple[str, str] | None:
    """Split the Python fence and derive a concise 1-2 sentence summary from OpenCodeInstruct."""
    match = PY_FENCE_PATTERN.search(solution)
    if not match:
        return None
    code = match.group(1).strip()
    if not code or len(code) > 2800 or len(problem) > 1500:
        return None

    trailing = solution[match.end() :].strip()
    prose = re.sub(r"```.*?```", "", trailing, flags=re.DOTALL)
    prose = re.sub(r"[`*_#]+", "", prose)
    prose = re.sub(r"\s+", " ", prose).strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prose) if len(s.strip()) > 15]
    if sentences:
        summary = " ".join(sentences[:2])[:240].strip()
    else:
        summary = ""
        try:
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node)
                    if doc:
                        summary = re.sub(r"\s+", " ", doc).strip()[:220]
                        break
        except SyntaxError:
            pass
        if not summary:
            summary = re.sub(r"\s+", " ", problem).strip()[:200]
    return code, summary


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write UTF-8 JSONL records to disk, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read all JSON objects from a `.jsonl` file."""
    if not path.exists():
        raise FileNotFoundError(f"Interim dataset file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_interim_sql(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    out_dir: Path,
) -> dict[str, int]:
    """Stage 1 (SQL): Stream and validate HF SQL samples into prompt-free `data/interim/sql/`."""
    total_needed = train_size + val_size
    buckets = list(dict.fromkeys(COMPLEXITY_BUCKET_MAP.values()))
    per_bucket_cap = (total_needed // len(buckets)) + 50
    collected: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dropped = 0

    # Stream lazily so multi-GB HF parquet shards never saturate 16GB local RAM.
    train_stream = load_dataset("gretelai/synthetic_text_to_sql", split="train", streaming=True)
    for row in train_stream:
        bucket = COMPLEXITY_BUCKET_MAP.get(row["sql_complexity"])
        if not bucket or len(collected[bucket]) >= per_bucket_cap:
            continue
        try:
            contract = SQLResponse(
                sql=row["sql"],
                tables_used=extract_tables_used(row["sql"], row["sql_context"]),
                is_read_only=is_sql_read_only(row["sql"]),
            )
        except ValidationError:
            dropped += 1
            continue

        collected[bucket].append(
            {
                "id": row["id"],
                "complexity": bucket,
                "sql_context": row["sql_context"].strip(),
                "sql_prompt": row["sql_prompt"].strip(),
                "sql": contract.sql,
                "tables_used": contract.tables_used,
                "is_read_only": contract.is_read_only,
            }
        )
        if all(len(collected[b]) >= per_bucket_cap for b in buckets):
            break

    rng = random.Random(seed)
    per_bucket_take = total_needed // len(buckets)
    merged: list[dict[str, Any]] = []
    for bucket in buckets:
        items = collected[bucket]
        rng.shuffle(items)
        merged.extend(items[:per_bucket_take])
    if len(merged) < total_needed:
        extras = [item for b in buckets for item in collected[b][per_bucket_take:]]
        rng.shuffle(extras)
        merged.extend(extras[: total_needed - len(merged)])
    rng.shuffle(merged)

    train_rows = merged[:train_size]
    val_rows = merged[train_size : train_size + val_size]

    # Keep only executable read-only SQLite queries so EX% evaluation is deterministic.
    test_rows: list[dict[str, Any]] = []
    test_stream = load_dataset("gretelai/synthetic_text_to_sql", split="test", streaming=True)
    for row in test_stream:
        if not is_sql_read_only(row["sql"]):
            continue
        if not can_execute_in_sqlite(row["sql_context"], row["sql"]):
            continue
        try:
            contract = SQLResponse(
                sql=row["sql"],
                tables_used=extract_tables_used(row["sql"], row["sql_context"]),
                is_read_only=True,
            )
        except ValidationError:
            continue
        test_rows.append(
            {
                "id": row["id"],
                "complexity": row["sql_complexity"],
                "sql_context": row["sql_context"].strip(),
                "sql_prompt": row["sql_prompt"].strip(),
                "gold_sql": contract.sql,
                "tables_used": contract.tables_used,
            }
        )
        if len(test_rows) >= test_size:
            break

    interim_sql_dir = out_dir / "interim" / "sql"
    write_jsonl(interim_sql_dir / "sql_gretelai_train.jsonl", train_rows)
    write_jsonl(interim_sql_dir / "sql_gretelai_val.jsonl", val_rows)
    write_jsonl(interim_sql_dir / "sql_gretelai_test.jsonl", test_rows)
    return {
        "interim_sql_train": len(train_rows),
        "interim_sql_val": len(val_rows),
        "interim_sql_test": len(test_rows),
        "sql_dropped": dropped,
    }


def build_interim_python(
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    out_dir: Path,
) -> dict[str, int]:
    """Stage 1 (Python): Stream OpenCodeInstruct and MBPP+ into `data/interim/python/`."""
    # Pre-index holdout MBPP+ function names to block benchmark leakage from training streams.
    mbpp_plus = load_dataset("evalplus/mbppplus", split="test")
    mbpp_func_names: set[str] = set()
    for row in mbpp_plus:
        mbpp_func_names.update(extract_top_level_func_names(row["code"]))

    total_needed = train_size + val_size
    valid_rows: list[dict[str, Any]] = []
    dropped_score = 0
    dropped_invalid = 0
    dropped_contaminated = 0

    oc_stream = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
    for row in oc_stream:
        try:
            score = float(row.get("average_test_score") or 0.0)
        except (TypeError, ValueError):
            dropped_score += 1
            continue
        if score < 1.0:
            dropped_score += 1
            continue

        extracted = extract_python_code_and_summary(row["input"], row["output"])
        if extracted is None:
            dropped_invalid += 1
            continue
        code, summary = extracted
        try:
            contract = PythonResponse(code=code, summary=summary)
        except ValidationError:
            dropped_invalid += 1
            continue

        if extract_top_level_func_names(contract.code) & mbpp_func_names:
            dropped_contaminated += 1
            continue

        valid_rows.append(
            {
                "id": row.get("id"),
                "problem": row["input"].strip(),
                "code": contract.code,
                "summary": contract.summary,
                "average_test_score": score,
                "example_test": extract_first_unit_test(row.get("unit_tests")),
            }
        )
        if len(valid_rows) >= total_needed:
            break

    rng = random.Random(seed)
    rng.shuffle(valid_rows)
    train_rows = valid_rows[:train_size]
    val_rows = valid_rows[train_size : train_size + val_size]

    mbpp_indices = list(range(len(mbpp_plus)))
    rng.shuffle(mbpp_indices)
    take_test = min(test_size, len(mbpp_plus))
    eval_rows: list[dict[str, Any]] = []
    for idx in mbpp_indices[:take_test]:
        row = mbpp_plus[idx]
        eval_rows.append(
            {
                "task_id": row["task_id"],
                "prompt": row["prompt"].strip(),
                "gold_code": row["code"],
                "test_imports": row["test_imports"],
                "test_list": row["test_list"],
                "plus_test_code": row["test"],
            }
        )

    interim_py_dir = out_dir / "interim" / "python"
    write_jsonl(interim_py_dir / "py_opencodeinstruct_train.jsonl", train_rows)
    write_jsonl(interim_py_dir / "py_opencodeinstruct_val.jsonl", val_rows)
    write_jsonl(interim_py_dir / "py_mbppplus_test.jsonl", eval_rows)
    return {
        "interim_python_train": len(train_rows),
        "interim_python_val": len(val_rows),
        "interim_python_mbpp_plus_test": len(eval_rows),
        "mbpp_blocked_func_names": len(mbpp_func_names),
        "python_dropped_score": dropped_score,
        "python_dropped_invalid": dropped_invalid,
        "python_dropped_contaminated": dropped_contaminated,
    }


def build_processed_from_interim(
    out_dir: Path,
    prompt_cfg: dict[str, Any],
) -> dict[str, int]:
    """Stage 2: Render prompt-free interim splits with `configs/prompts.yaml` to processed."""
    interim_dir = out_dir / "interim"
    processed_dir = out_dir / "processed"
    prompt_version = prompt_cfg["version"]

    sql_cfg = prompt_cfg["skills"]["sql_copilot"]
    sql_system = render_system_prompt(sql_cfg)
    sql_user_tpl = sql_cfg["user_template"]

    py_cfg = prompt_cfg["skills"]["python_code"]
    py_system = render_system_prompt(py_cfg)
    py_user_tpl = py_cfg["user_template"]
    py_user_tpl_ex = py_cfg["user_template_with_example"]

    stats: dict[str, int] = {}

    for split_name in ("train", "val"):
        filename = f"sql_gretelai_{split_name}.jsonl"
        rows = read_jsonl(interim_dir / "sql" / filename)
        rendered: list[dict[str, Any]] = []
        for row in rows:
            contract = SQLResponse(
                sql=row["sql"],
                tables_used=row["tables_used"],
                is_read_only=row["is_read_only"],
            )
            user_prompt = sql_user_tpl.format(
                schema=row["sql_context"], question=row["sql_prompt"]
            )
            rendered.append(
                {
                    "messages": [
                        {"role": "system", "content": sql_system},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": contract.model_dump_json()},
                    ],
                    "meta": {
                        "skill": "sql_copilot",
                        "complexity": row["complexity"],
                        "id": row["id"],
                        "prompt_version": prompt_version,
                    },
                }
            )
        write_jsonl(processed_dir / "sql" / filename, rendered)
        stats[f"processed_sql_{split_name}"] = len(rendered)

    sql_test_rows = read_jsonl(interim_dir / "sql" / "sql_gretelai_test.jsonl")
    rendered_sql_test = [
        {
            "id": row["id"],
            "complexity": row["complexity"],
            "sql_context": row["sql_context"],
            "gold_sql": row["gold_sql"],
            "prompt_version": prompt_version,
            "messages": [
                {"role": "system", "content": sql_system},
                {
                    "role": "user",
                    "content": sql_user_tpl.format(
                        schema=row["sql_context"], question=row["sql_prompt"]
                    ),
                },
            ],
        }
        for row in sql_test_rows
    ]
    write_jsonl(processed_dir / "sql" / "sql_gretelai_test.jsonl", rendered_sql_test)
    stats["processed_sql_test"] = len(rendered_sql_test)

    for split_name in ("train", "val"):
        filename = f"py_opencodeinstruct_{split_name}.jsonl"
        rows = read_jsonl(interim_dir / "python" / filename)
        rendered_py: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            contract = PythonResponse(code=row["code"], summary=row["summary"])
            example_assert = row.get("example_test")
            # Mix 50% <example_test> prompts to match both prod and MBPP+ eval inputs.
            if example_assert and idx % 2 == 0:
                user_prompt = py_user_tpl_ex.format(
                    task=row["problem"], example_test=example_assert
                )
            else:
                user_prompt = py_user_tpl.format(task=row["problem"])
            rendered_py.append(
                {
                    "messages": [
                        {"role": "system", "content": py_system},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": contract.model_dump_json()},
                    ],
                    "meta": {
                        "skill": "python_code",
                        "id": row["id"],
                        "average_test_score": row["average_test_score"],
                        "prompt_version": prompt_version,
                    },
                }
            )
        write_jsonl(processed_dir / "python" / filename, rendered_py)
        stats[f"processed_python_{split_name}"] = len(rendered_py)

    mbpp_rows = read_jsonl(interim_dir / "python" / "py_mbppplus_test.jsonl")
    rendered_mbpp = [
        {
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "gold_code": row["gold_code"],
            "test_imports": row["test_imports"],
            "test_list": row["test_list"],
            "plus_test_code": row["plus_test_code"],
            "prompt_version": prompt_version,
            "messages": [
                {"role": "system", "content": py_system},
                {
                    "role": "user",
                    "content": py_user_tpl_ex.format(
                        task=row["prompt"],
                        example_test=row["test_list"][0] if row["test_list"] else "",
                    ),
                },
            ],
        }
        for row in mbpp_rows
    ]
    write_jsonl(processed_dir / "python" / "py_mbppplus_test.jsonl", rendered_mbpp)
    stats["processed_python_mbpp_plus_test"] = len(rendered_mbpp)
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare DevDesk-AI datasets (2 stages: interim -> processed)."
    )
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="smoke",
        help="smoke: small subset for fast checks; full: 3500 train / 200 val / 300 test.",
    )
    parser.add_argument(
        "--stage",
        choices=["interim", "processed", "all"],
        default="all",
        help="interim: stream & clean HF data; processed: render YAML prompts; all: run both.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS_PATH)
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    prompt_cfg = load_prompt_config(args.prompts)
    if args.mode == "smoke":
        train_n, val_n, test_n = 50, 10, 20
    else:
        train_n, val_n, test_n = 3500, 200, 300

    summary: dict[str, Any] = {"mode": args.mode, "stage": args.stage}
    if args.stage in ("interim", "all"):
        summary.update(build_interim_sql(train_n, val_n, test_n, args.seed, args.out_dir))
        summary.update(build_interim_python(train_n, val_n, test_n, args.seed, args.out_dir))
    if args.stage in ("processed", "all"):
        summary["prompt_version"] = prompt_cfg["version"]
        summary.update(build_processed_from_interim(args.out_dir, prompt_cfg))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
