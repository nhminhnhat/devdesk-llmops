"""Recompute offline evaluation metrics, Python error forensics, JSON report, and MLflow logs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.evals.eval_python import evaluate_python_sample, summarize_python_results  # noqa: E402
from backend.models.contracts import PythonResponse  # noqa: E402

FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)
PYTHON_RUNS = ("python_base", "python_coder7b", "python_lora")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _run_key(row: dict[str, Any]) -> str:
    skill = row["skill"]
    adapter = (row.get("adapter_id") or "").lower()
    if adapter:
        return f"{skill}_lora"
    if "coder-7b" in row["model_id"].lower():
        return f"{skill}_coder7b"
    return f"{skill}_base"


def compute_python_relaxed_and_forensics(
    eval_dir: Path, samples_path: Path
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Compute relaxed fence-stripped MBPP/MBPP+ scores and raw formatting forensics on CPU."""
    samples = _load_jsonl(samples_path)
    per_run: dict[str, dict[str, Any]] = {}
    pred_rows_by_run: dict[str, list[dict[str, Any]]] = {}

    for run_name in PYTHON_RUNS:
        rows = _load_jsonl(eval_dir / run_name / "predictions.jsonl")
        pred_rows_by_run[run_name] = rows
        starts_brace = 0
        starts_python_fence = 0
        embedded_summary = 0
        double_escaped_newline = 0
        relaxed_results = []

        for sample, row in zip(samples, rows, strict=True):
            raw = row["raw_output"]
            stripped = raw.lstrip()
            if stripped.startswith("{"):
                starts_brace += 1
                if not row["json_valid"]:
                    double_escaped_newline += 1
            elif stripped.startswith("```python"):
                starts_python_fence += 1

            relaxed_raw = raw
            if not row["json_valid"] and (match := FENCE_RE.search(raw)):
                code = match.group(1).strip()
                try:
                    PythonResponse(code=code, summary="")
                except ValidationError:
                    if "\nsummary:" in code.lower():
                        embedded_summary += 1
                relaxed_raw = json.dumps({"code": code, "summary": ""})
            relaxed_results.append(
                evaluate_python_sample(sample, relaxed_raw, output_tokens=row.get("output_tokens"))
            )

        relaxed_summary = summarize_python_results(relaxed_results)
        per_run[run_name] = {
            "relaxed_mbpp_base_pass1_pct": relaxed_summary["mbpp_base_pass1_pct"],
            "relaxed_mbpp_plus_pass1_pct": relaxed_summary["mbpp_plus_pass1_pct"],
            "relaxed_error_breakdown": relaxed_summary["error_breakdown"],
            "forensics": {
                "total": len(rows),
                "starts_brace": starts_brace,
                "starts_python_fence": starts_python_fence,
                "embedded_summary_in_fence": embedded_summary,
                "double_escaped_newline": double_escaped_newline,
            },
        }

    evidence = _extract_evidence_examples(pred_rows_by_run)
    return per_run, evidence


def _extract_evidence_examples(pred_rows_by_run: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    coder_rows = pred_rows_by_run["python_coder7b"]
    base_rows = pred_rows_by_run["python_base"]
    lora_rows = pred_rows_by_run["python_lora"]

    fence_idx = next(
        (i for i, r in enumerate(coder_rows) if "\nsummary:" in r["raw_output"].lower()),
        0,
    )
    escape_idx = next(
        (
            i
            for i, r in enumerate(base_rows)
            if r["raw_output"].lstrip().startswith("{") and not r["json_valid"]
        ),
        None,
    )

    evidence: dict[str, Any] = {
        "same_task_comparison": {
            "task_id": coder_rows[fence_idx]["task_id"],
            "python_coder7b_raw": coder_rows[fence_idx]["raw_output"][:360],
            "python_base_raw": base_rows[fence_idx]["raw_output"][:360],
            "python_lora_raw": lora_rows[fence_idx]["raw_output"][:360],
        }
    }
    if escape_idx is not None:
        evidence["double_escape_example"] = {
            "task_id": base_rows[escape_idx]["task_id"],
            "python_base_raw": base_rows[escape_idx]["raw_output"][:320],
            "error_detail": (base_rows[escape_idx].get("error_detail") or "")[:200],
        }
    return evidence


def build_report(eval_dir: Path, py_samples_path: Path) -> dict[str, Any]:
    """Assemble compact evaluation report combining strict accuracy metrics and Python forensics."""
    summary_rows = json.loads((eval_dir / "summary_table.json").read_text(encoding="utf-8"))
    py_extra, evidence = compute_python_relaxed_and_forensics(eval_dir, py_samples_path)

    sql_results: dict[str, dict[str, Any]] = {}
    python_results: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        key = _run_key(row)
        if row["skill"] == "sql":
            sql_results[key] = row
        elif row["skill"] == "python":
            python_results[key] = {**row, **py_extra[key]}

    order_sql = ("sql_base", "sql_coder7b", "sql_lora")
    order_py = ("python_base", "python_coder7b", "python_lora")
    return {
        "sql_results": [sql_results[k] for k in order_sql if k in sql_results],
        "python_results": [python_results[k] for k in order_py if k in python_results],
        "evidence_samples": evidence,
    }


def format_markdown_tables(report: dict[str, Any]) -> str:
    """Format Table 1A (SQL) and Table 1B (Python Strict vs. Relaxed) as Markdown."""
    lines = [
        "### Table 1A — SQL Copilot (gretelai, n = 300 All / 235 Populated)",
        "| Run | Strict JSON% | Exec OK% | EX% (All 300) | EX% (Populated 235) | Avg Tokens |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in report["sql_results"]:
        lines.append(
            f"| `{_run_key(r)}` | {r['json_compliance_pct']:.2f}% | {r['sqlite_exec_ok_pct']:.2f}% "
            f"| {r['sqlite_ex_pct']:.2f}% | {r['sqlite_ex_populated_only_pct']:.2f}% "
            f"| {r['avg_output_tokens']:.2f} |"
        )
    lines.extend(
        [
            "",
            "### Table 1B — Python Code (MBPP+, n = 300, Strict API vs. Relaxed Code-Only)",
            "| Run | Strict JSON% | Strict Base | Strict MBPP+ "
            "| Relaxed Base | Relaxed MBPP+ | Avg Tokens |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in report["python_results"]:
        lines.append(
            f"| `{_run_key(r)}` | {r['json_compliance_pct']:.2f}% "
            f"| {r['mbpp_base_pass1_pct']:.2f}% "
            f"| {r['mbpp_plus_pass1_pct']:.2f}% | {r['relaxed_mbpp_base_pass1_pct']:.2f}% "
            f"| {r['relaxed_mbpp_plus_pass1_pct']:.2f}% | {r['avg_output_tokens']:.2f} |"
        )
    return "\n".join(lines)


def log_to_mlflow(report: dict[str, Any], report_path: Path | None) -> None:
    """Log all 6 evaluation runs and the JSON report to Local MLflow."""
    load_dotenv()
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or f"file:{(REPO_ROOT / 'mlruns').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "devdesk-llmops-phase1"))

    param_keys = (
        "skill",
        "model_id",
        "adapter_id",
        "adapter_revision",
        "load_in_4bit",
        "data_path",
        "total",
        "max_new_tokens",
        "evaluated_at_utc",
    )
    for row in [*report["sql_results"], *report["python_results"]]:
        run_name = _run_key(row)
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(row.get(k)) for k in param_keys})
            metrics: dict[str, float] = {}
            for k, v in row.items():
                if (k.endswith("_pct") or k.startswith("avg_output_")) and isinstance(
                    v, (int, float)
                ):
                    metrics[k] = float(v)
            if "forensics" in row:
                for fk, fv in row["forensics"].items():
                    if fk != "total":
                        metrics[f"forensics_{fk}"] = float(fv)
            mlflow.log_metrics(metrics)
            if report_path and report_path.exists():
                mlflow.log_artifact(str(report_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate evaluation report & log to MLflow.")
    parser.add_argument("--eval-dir", type=Path, default=Path("outputs/evals/latest"))
    parser.add_argument(
        "--python-samples",
        type=Path,
        default=Path("data/processed/python/py_mbppplus_test.jsonl"),
    )
    parser.add_argument("--export-json", type=Path, default=None)
    parser.add_argument("--log-mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args.eval_dir, args.python_samples)
    if args.export_json:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Exported compact report -> {args.export_json}")
    print(format_markdown_tables(report))
    if args.log_mlflow:
        log_to_mlflow(report, args.export_json)
        print("Logged all 6 evaluation runs to MLflow.")


if __name__ == "__main__":
    main()
