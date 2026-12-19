"""Streaming vLLM serving benchmark for Prefix Caching and GPU Pareto Table 2 metrics."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiohttp

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models.contracts import PythonResponse, SQLResponse  # noqa: E402
from modal_serving.vllm_server import GPU_PROFILES, calc_cost_per_1m_tokens  # noqa: E402
from training.prepare_data import load_prompt_config, render_system_prompt  # noqa: E402

RETRYABLE_HTTP_CODES = {502, 503, 504}
PREFIX_QUERY_METRIC = "vllm:prefix_cache_queries_total"
PREFIX_HIT_METRIC = "vllm:prefix_cache_hits_total"
WAVE_REQUEST_COUNTS = {1: 4, 5: 10, 10: 20}

LONG_SQL_SCHEMA = """CREATE TABLE departments (
    department_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    cost_center TEXT NOT NULL,
    budget_usd REAL NOT NULL,
    location TEXT NOT NULL,
    head_user_id INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(department_id),
    role TEXT NOT NULL,
    seniority_level TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    hired_at TEXT NOT NULL,
    manager_id INTEGER REFERENCES users(user_id)
);

CREATE TABLE projects (
    project_id INTEGER PRIMARY KEY,
    code TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    department_id INTEGER NOT NULL REFERENCES departments(department_id),
    owner_user_id INTEGER NOT NULL REFERENCES users(user_id),
    status TEXT NOT NULL,
    allocated_budget_usd REAL NOT NULL,
    start_date TEXT NOT NULL,
    target_end_date TEXT
);

CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    subcategory TEXT NOT NULL,
    unit_price_usd REAL NOT NULL,
    unit_cost_usd REAL NOT NULL,
    is_subscription INTEGER NOT NULL DEFAULT 0,
    discontinued INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    sales_rep_id INTEGER REFERENCES users(user_id),
    project_id INTEGER REFERENCES projects(project_id),
    status TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    subtotal_usd REAL NOT NULL,
    discount_usd REAL NOT NULL DEFAULT 0,
    tax_usd REAL NOT NULL DEFAULT 0,
    total_usd REAL NOT NULL,
    created_at TEXT NOT NULL,
    paid_at TEXT
);

CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    quantity INTEGER NOT NULL,
    unit_price_usd REAL NOT NULL,
    discount_pct REAL NOT NULL DEFAULT 0,
    line_total_usd REAL NOT NULL
);

CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    order_id INTEGER NOT NULL REFERENCES orders(order_id),
    issued_at TEXT NOT NULL,
    due_at TEXT NOT NULL,
    paid_at TEXT,
    amount_due_usd REAL NOT NULL,
    amount_paid_usd REAL NOT NULL DEFAULT 0,
    payment_method TEXT,
    status TEXT NOT NULL
);

CREATE TABLE audit_logs (
    log_id INTEGER PRIMARY KEY,
    actor_user_id INTEGER REFERENCES users(user_id),
    entity_type TEXT NOT NULL,
    entity_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    payload_summary TEXT,
    ip_address TEXT,
    created_at TEXT NOT NULL
);"""

PREFIX_QUESTIONS = [
    "List the top 5 departments by total allocated project budget.",
    "Return the top 10 customers by total paid order value in USD.",
    "Count active users per department sorted from highest to lowest.",
    "Find paid orders whose discount exceeds 15 percent of subtotal.",
    "Compute total revenue and gross margin per product category.",
    "List overdue unpaid invoices with order status and days past due.",
    "Find the top 5 sales reps by number of paid orders this year.",
    "Return average order value grouped by project status.",
    "List discontinued products that still appear in order_items.",
    "Count audit_logs entries per action type for orders entity.",
    "Find departments with no active projects currently assigned.",
]

SHORT_SQL_SCHEMA = """CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    total_amount REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);"""

SHORT_SQL_QUESTIONS = [
    "Return the top 5 customers by total paid order amount.",
    "Count orders grouped by status ordered descending.",
    "Calculate average total_amount for completed orders.",
    "Find customers with at least 3 paid orders.",
    "List monthly total_amount totals sorted by month.",
]

PYTHON_TASKS = [
    (
        "Write `moving_average(values, window)` returning sliding-window means rounded to 2 dec.",
        "assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]",
    ),
    (
        "Write `chunk_list(items, size)` splitting a list into chunks of length up to size.",
        "assert chunk_list([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
    ),
    (
        "Write `flatten_dict(data, sep='.')` flattening nested dicts into dotted keys.",
        "assert flatten_dict({'a': {'b': 1}}) == {'a.b': 1}",
    ),
    (
        "Write `unique_preserve_order(items)` removing duplicates while preserving first order.",
        "assert unique_preserve_order([3, 1, 3, 2, 1]) == [3, 1, 2]",
    ),
    (
        "Write `safe_divide(a, b, default=0.0)` returning default when b is zero.",
        "assert safe_divide(10, 0, -1.0) == -1.0",
    ),
]


@dataclass(frozen=True)
class RequestMetric:
    """Timing, token usage, and validation outcome for one streaming request."""

    skill: str
    ok: bool
    json_valid: bool
    ttft_sec: float
    e2e_sec: float
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100], returning 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def parse_prometheus_counters(metrics_text: str) -> dict[str, float]:
    """Sum vLLM prefix cache query/hit counters from Prometheus text exposition."""
    totals = {PREFIX_QUERY_METRIC: 0.0, PREFIX_HIT_METRIC: 0.0}
    for raw_line in metrics_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        for key in totals:
            if line.startswith(key) and line[len(key) : len(key) + 1] in {"{", " ", "\t"}:
                totals[key] += float(line.rsplit(None, 1)[-1])
                break
    return totals


def _build_case(
    skill: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    max_tokens: int,
) -> dict[str, Any]:
    return {
        "skill": skill,
        "payload": {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "guided_json": json_schema,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    }


def build_prefix_cases() -> list[dict[str, Any]]:
    """Build 1 warm-up + 10 SQL cases sharing one long CREATE TABLE prefix."""
    sql_cfg = load_prompt_config(REPO_ROOT / "configs/prompts.yaml")["skills"]["sql_copilot"]
    sys_prompt = render_system_prompt(sql_cfg)
    schema = SQLResponse.model_json_schema()
    return [
        _build_case(
            skill="sql",
            model="sql-copilot-lora",
            system_prompt=sys_prompt,
            user_prompt=sql_cfg["user_template"].format(schema=LONG_SQL_SCHEMA, question=q),
            json_schema=schema,
            max_tokens=256,
        )
        for q in PREFIX_QUESTIONS
    ]


def build_sweep_cases(num_requests: int) -> list[dict[str, Any]]:
    """Build alternating SQL and Python LoRA requests for concurrency sweeps."""
    skills = load_prompt_config(REPO_ROOT / "configs/prompts.yaml")["skills"]
    sql_cfg, py_cfg = skills["sql_copilot"], skills["python_code"]
    sql_sys, py_sys = render_system_prompt(sql_cfg), render_system_prompt(py_cfg)
    sql_schema, py_schema = SQLResponse.model_json_schema(), PythonResponse.model_json_schema()

    cases: list[dict[str, Any]] = []
    for idx in range(num_requests):
        if idx % 2 == 0:
            q = SHORT_SQL_QUESTIONS[(idx // 2) % len(SHORT_SQL_QUESTIONS)]
            cases.append(
                _build_case(
                    skill="sql",
                    model="sql-copilot-lora",
                    system_prompt=sql_sys,
                    user_prompt=sql_cfg["user_template"].format(
                        schema=SHORT_SQL_SCHEMA, question=q
                    ),
                    json_schema=sql_schema,
                    max_tokens=220,
                )
            )
        else:
            task, example = PYTHON_TASKS[(idx // 2) % len(PYTHON_TASKS)]
            cases.append(
                _build_case(
                    skill="python",
                    model="python-code-lora",
                    system_prompt=py_sys,
                    user_prompt=py_cfg["user_template_with_example"].format(
                        task=task, example_test=example
                    ),
                    json_schema=py_schema,
                    max_tokens=280,
                )
            )
    return cases


def summarize_wave(
    concurrency: int,
    wall_sec: float,
    metrics: list[RequestMetric],
    rate_per_hour_usd: float,
    prefix_before: dict[str, float],
    prefix_after: dict[str, float],
) -> dict[str, Any]:
    """Aggregate latency percentiles, throughput, JSON validity, cost, and cache hit rate."""
    ok_rows = [m for m in metrics if m.ok]
    num_req = len(metrics)
    ok_count = len(ok_rows)
    json_ok = sum(1 for m in ok_rows if m.json_valid)

    ttfts_ms = [m.ttft_sec * 1000.0 for m in ok_rows]
    e2es_ms = [m.e2e_sec * 1000.0 for m in ok_rows]
    tpots_ms = [
        ((m.e2e_sec - m.ttft_sec) / max(1, m.completion_tokens - 1)) * 1000.0
        if m.completion_tokens > 1
        else 0.0
        for m in ok_rows
    ]
    total_out = sum(m.completion_tokens for m in ok_rows)
    out_tps = round(total_out / wall_sec, 2) if wall_sec > 0 and total_out > 0 else 0.0
    cost_1m = calc_cost_per_1m_tokens(rate_per_hour_usd, out_tps) if out_tps > 0 else None

    q_delta = max(0.0, prefix_after[PREFIX_QUERY_METRIC] - prefix_before[PREFIX_QUERY_METRIC])
    h_delta = max(0.0, prefix_after[PREFIX_HIT_METRIC] - prefix_before[PREFIX_HIT_METRIC])
    hit_pct = round((h_delta / q_delta) * 100.0, 2) if q_delta > 0 else 0.0

    return {
        "concurrency": concurrency,
        "num_requests": num_req,
        "success_count": ok_count,
        "success_rate_pct": round((ok_count / num_req) * 100.0, 2) if num_req else 0.0,
        "json_valid_pct": round((json_ok / num_req) * 100.0, 2) if num_req else 0.0,
        "wall_sec": round(wall_sec, 3),
        "mean_ttft_ms": round(sum(ttfts_ms) / len(ttfts_ms), 2) if ttfts_ms else 0.0,
        "p50_ttft_ms": round(percentile(ttfts_ms, 50), 2),
        "p95_ttft_ms": round(percentile(ttfts_ms, 95), 2),
        "p50_tpot_ms": round(percentile(tpots_ms, 50), 2),
        "p95_tpot_ms": round(percentile(tpots_ms, 95), 2),
        "p95_e2e_ms": round(percentile(e2es_ms, 95), 2),
        "total_output_tokens": total_out,
        "output_tok_per_sec": out_tps,
        "cost_per_1m_tokens_usd": cost_1m,
        "prefix_cache_queries_delta": round(q_delta, 1),
        "prefix_cache_hits_delta": round(h_delta, 1),
        "prefix_cache_hit_pct": hit_pct,
    }


def _validate_skill_json(skill: str, raw_text: str) -> bool:
    try:
        if skill == "sql":
            SQLResponse.model_validate_json(raw_text)
        else:
            PythonResponse.model_validate_json(raw_text)
        return True
    except Exception:
        return False


async def _wait_for_models(
    session: aiohttp.ClientSession, base_url: str, timeout: int
) -> tuple[list[str], float]:
    url = f"{base_url}/v1/models"
    start = time.monotonic()
    deadline = start + timeout
    last_error = "no response yet"
    while time.monotonic() < deadline:
        req_timeout = aiohttp.ClientTimeout(total=min(60, max(5, deadline - time.monotonic())))
        try:
            async with session.get(url, timeout=req_timeout) as resp:
                body = await resp.text()
                if resp.status == 200:
                    ids = [str(m["id"]) for m in json.loads(body).get("data", []) if "id" in m]
                    return ids, round(time.monotonic() - start, 2)
                last_error = f"HTTP {resp.status}: {body[:200]}"
                if resp.status not in RETRYABLE_HTTP_CODES:
                    raise SystemExit(f"FAIL GET /v1/models -> {last_error}")
        except (aiohttp.ClientError, TimeoutError) as exc:
            last_error = str(exc) or type(exc).__name__
            print(
                f"  waiting for vLLM... ({time.monotonic() - start:.0f}s/{timeout}s: {last_error})",
                flush=True,
            )
            await asyncio.sleep(2)
            continue
        await asyncio.sleep(3)
    raise SystemExit(f"FAIL timed out after {timeout}s waiting for {url} ({last_error})")


async def _scrape_prefix_counters(
    session: aiohttp.ClientSession, base_url: str
) -> dict[str, float]:
    try:
        async with session.get(
            f"{base_url}/metrics", timeout=aiohttp.ClientTimeout(total=30)
        ) as resp:
            if resp.status != 200:
                return {PREFIX_QUERY_METRIC: 0.0, PREFIX_HIT_METRIC: 0.0}
            return parse_prometheus_counters(await resp.text())
    except (aiohttp.ClientError, TimeoutError):
        return {PREFIX_QUERY_METRIC: 0.0, PREFIX_HIT_METRIC: 0.0}


async def _send_streaming_request(
    session: aiohttp.ClientSession,
    base_url: str,
    case: dict[str, Any],
    sem: asyncio.Semaphore,
) -> RequestMetric:
    skill = case["skill"]
    async with sem:
        start = time.monotonic()
        ttft_sec: float | None = None
        chunks: list[str] = []
        non_empty_chunks = 0
        prompt_tokens = 0
        completion_tokens = 0
        try:
            async with session.post(
                f"{base_url}/v1/chat/completions",
                json=case["payload"],
                timeout=aiohttp.ClientTimeout(total=180),
            ) as resp:
                if resp.status != 200:
                    err = (await resp.text())[:240]
                    return RequestMetric(
                        skill, False, False, 0.0, 0.0, 0, 0, f"HTTP {resp.status}: {err}"
                    )
                async for raw_line in resp.content:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    if event.get("usage"):
                        usage = event["usage"]
                        prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        completion_tokens = int(usage.get("completion_tokens") or 0)
                    choices = event.get("choices") or []
                    if choices:
                        piece = (choices[0].get("delta") or {}).get("content") or ""
                        if piece:
                            if ttft_sec is None:
                                ttft_sec = time.monotonic() - start
                            chunks.append(piece)
                            non_empty_chunks += 1
        except (aiohttp.ClientError, TimeoutError, json.JSONDecodeError) as exc:
            return RequestMetric(skill, False, False, 0.0, time.monotonic() - start, 0, 0, str(exc))

        e2e_sec = time.monotonic() - start
        raw_text = "".join(chunks)
        out_tok = completion_tokens or non_empty_chunks
        return RequestMetric(
            skill=skill,
            ok=True,
            json_valid=_validate_skill_json(skill, raw_text),
            ttft_sec=ttft_sec if ttft_sec is not None else e2e_sec,
            e2e_sec=e2e_sec,
            prompt_tokens=prompt_tokens,
            completion_tokens=out_tok,
        )


def _print_summary_table(report: dict[str, Any]) -> None:
    print(
        f"\nBenchmark: gpu={report['gpu_profile']} scenario={report['scenario']} "
        f"prefix_caching={report['prefix_caching']} rate=${report['rate_per_hour_usd']}/h"
    )
    print(
        "| conc | ok/n | JSON% | p50 TTFT (ms) | p95 TTFT (ms) | p50 TPOT (ms) "
        "| out tok/s | $/1M tok | prefix hit% |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for w in report["waves"]:
        cost_str = f"${w['cost_per_1m_tokens_usd']:.4f}" if w["cost_per_1m_tokens_usd"] else "n/a"
        print(
            f"| {w['concurrency']} | {w['success_count']}/{w['num_requests']} "
            f"| {w['json_valid_pct']:.1f} | {w['p50_ttft_ms']:.1f} | {w['p95_ttft_ms']:.1f} "
            f"| {w['p50_tpot_ms']:.1f} | {w['output_tok_per_sec']:.2f} "
            f"| {cost_str} | {w['prefix_cache_hit_pct']:.1f} |"
        )


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Wait for vLLM readiness, warm up, run requested scenario, and save JSON report."""
    base_url = args.base_url.rstrip("/")
    profile = GPU_PROFILES[args.gpu_profile]
    async with aiohttp.ClientSession() as session:
        model_ids, boot_sec = await _wait_for_models(session, base_url, args.startup_timeout)
        print(f"Ready in {boot_sec}s; models={model_ids}", flush=True)

        waves: list[dict[str, Any]] = []
        if args.scenario == "prefix":
            cases = build_prefix_cases()
            print("Warm-up (1 SQL long-schema request)...", flush=True)
            await _send_streaming_request(session, base_url, cases[0], asyncio.Semaphore(1))
            before = await _scrape_prefix_counters(session, base_url)
            start = time.monotonic()
            sem = asyncio.Semaphore(1)
            results = [
                await _send_streaming_request(session, base_url, case, sem) for case in cases[1:]
            ]
            wall_sec = time.monotonic() - start
            after = await _scrape_prefix_counters(session, base_url)
            waves.append(
                summarize_wave(1, wall_sec, results, profile.rate_per_hour_usd, before, after)
            )
        else:
            warmup_cases = build_sweep_cases(2)
            print("Warm-up (1 SQL + 1 Python request)...", flush=True)
            sem_w = asyncio.Semaphore(1)
            for wc in warmup_cases:
                await _send_streaming_request(session, base_url, wc, sem_w)
            concs = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
            for conc in concs:
                n_req = WAVE_REQUEST_COUNTS.get(conc, max(conc * 2, 4))
                cases = build_sweep_cases(n_req)
                print(f"Running wave concurrency={conc}, requests={n_req}...", flush=True)
                before = await _scrape_prefix_counters(session, base_url)
                start = time.monotonic()
                sem = asyncio.Semaphore(conc)
                results = await asyncio.gather(
                    *(_send_streaming_request(session, base_url, c, sem) for c in cases)
                )
                wall_sec = time.monotonic() - start
                after = await _scrape_prefix_counters(session, base_url)
                waves.append(
                    summarize_wave(
                        conc, wall_sec, list(results), profile.rate_per_hour_usd, before, after
                    )
                )

    report = {
        "evaluated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "base_url": base_url,
        "gpu_profile": profile.name,
        "modal_gpu": profile.modal_gpu,
        "rate_per_hour_usd": profile.rate_per_hour_usd,
        "dtype": profile.dtype,
        "quantization": profile.quantization,
        "scenario": args.scenario,
        "prefix_caching": args.prefix_caching,
        "boot_wait_sec": boot_sec,
        "models_loaded": model_ids,
        "waves": waves,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _print_summary_table(report)
    print(f"\nSaved JSON report -> {args.output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark live Modal vLLM serving endpoint.")
    parser.add_argument("--base-url", required=True, help="Base HTTPS URL of Modal vLLM server.")
    parser.add_argument(
        "--gpu-profile",
        required=True,
        choices=sorted(GPU_PROFILES),
        help="GPU profile key matching modal_serving/vllm_server.py.",
    )
    parser.add_argument("--scenario", required=True, choices=["prefix", "sweep"])
    parser.add_argument("--prefix-caching", choices=["on", "off"], default="on")
    parser.add_argument("--concurrencies", default="1,5,10")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--startup-timeout", type=int, default=360)
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))


if __name__ == "__main__":
    main()
