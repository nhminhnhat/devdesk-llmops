"""Async FastAPI Gateway SLA & HPA load tester using httpx.AsyncClient."""

import argparse
import asyncio
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx

SHARED_SQL_SCHEMA = (
    "CREATE TABLE users (id INT, email TEXT, country TEXT, active INT);\n"
    "CREATE TABLE orders (id INT, user_id INT, total REAL, created_at TEXT);"
)

HOT_REPEAT_PROMPTS: tuple[tuple[str, str], ...] = (
    ("sql_copilot", f"{SHARED_SQL_SCHEMA}\nList emails of active users."),
    ("sql_copilot", f"{SHARED_SQL_SCHEMA}\nTotal revenue by country for paid orders."),
    ("python_code", "Write a Python function returning the sum of the k largest integers."),
)

PROMQL_QUERIES: dict[str, str] = {
    "rps": "sum(rate(devdesk_gateway_requests_total[1m]))",
    "cache_hit_pct": (
        'sum(rate(devdesk_cache_events_total{outcome="hit"}[2m])) / '
        "sum(rate(devdesk_cache_events_total[2m])) * 100"
    ),
    "p95_latency_ms": (
        "histogram_quantile(0.95, sum by (le) "
        "(rate(devdesk_gateway_request_duration_seconds_bucket[2m]))) * 1000"
    ),
    "guardrail_block_pct": (
        'sum(rate(devdesk_guardrail_events_total{outcome="blocked"}[2m])) / '
        "sum(rate(devdesk_guardrail_events_total[2m])) * 100"
    ),
}


def build_request_payload(seq: int, rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Generate a realistic 30% repeat / 50% shared-schema / 20% fresh request payload."""
    bucket = rng.random()
    if bucket < 0.30:
        route, content = HOT_REPEAT_PROMPTS[seq % len(HOT_REPEAT_PROMPTS)]
        kind = "repeat"
    elif bucket < 0.80:
        route = "sql_copilot"
        content = f"{SHARED_SQL_SCHEMA}\nFind active users matching filter #{seq}."
        kind = "shared_schema"
    else:
        route = "python_code"
        content = f"Write a self-contained Python helper for task #{seq}."
        kind = "fresh"
    return kind, {
        "route": route,
        "temperature": 0.0,
        "messages": [{"role": "user", "content": content}],
    }


def percentile(values: list[float], q: float) -> float:
    """Compute linear-interpolated percentile in [0, 1] without numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def summarize_stage(
    *,
    concurrency: int,
    duration_sec: float,
    samples: list[dict[str, Any]],
    hpa_timeline: list[dict[str, Any]] | None = None,
    sla_p95_ms: float = 500.0,
    sla_error_rate_pct: float = 1.0,
) -> dict[str, Any]:
    """Aggregate per-request outcomes into a single concurrency summary row."""
    total = len(samples)
    ok_samples = [s for s in samples if s["ok"]]
    ok_count = len(ok_samples)
    err_count = total - ok_count
    err_rate = (err_count / total * 100.0) if total else 0.0

    latencies = [s["latency_ms"] for s in ok_samples]
    hit_lats = [s["latency_ms"] for s in ok_samples if s["cache_hit"]]
    miss_lats = [s["latency_ms"] for s in ok_samples if not s["cache_hit"]]
    hit_pct = (len(hit_lats) / ok_count * 100.0) if ok_count else 0.0

    p50 = percentile(latencies, 0.50)
    p95 = percentile(latencies, 0.95)
    p99 = percentile(latencies, 0.99)
    rps = total / duration_sec if duration_sec > 0 else 0.0

    timeline = hpa_timeline or []
    peak_replicas = max((t["current_replicas"] for t in timeline), default=1)
    peak_cpu_pct = max(
        (t["cpu_utilization_pct"] for t in timeline if t["cpu_utilization_pct"] is not None),
        default=None,
    )

    return {
        "concurrency": concurrency,
        "duration_sec": round(duration_sec, 2),
        "total_requests": total,
        "ok_requests": ok_count,
        "error_requests": err_count,
        "error_rate_pct": round(err_rate, 2),
        "rps": round(rps, 2),
        "cache_hit_pct": round(hit_pct, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "p99_ms": round(p99, 2),
        "hit_p50_ms": round(percentile(hit_lats, 0.50), 2),
        "miss_p50_ms": round(percentile(miss_lats, 0.50), 2),
        "hpa_peak_replicas": peak_replicas,
        "hpa_peak_cpu_pct": peak_cpu_pct,
        "sla_pass": bool(total > 0 and p95 < sla_p95_ms and err_rate < sla_error_rate_pct),
        "hpa_timeline": timeline,
    }


def snapshot_k8s_hpa(
    namespace: str,
    hpa_name: str = "devdesk-gateway-hpa",
) -> dict[str, Any] | None:
    """Read live HPA replicas and CPU utilization via kubectl (returns None if unavailable)."""
    kubectl = shutil.which("kubectl") or str(Path.home() / ".local" / "bin" / "kubectl")
    if not Path(kubectl).exists():
        return None
    proc = subprocess.run(
        [kubectl, "get", "hpa", hpa_name, "-n", namespace, "-o", "json"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if proc.returncode != 0:
        return None
    data = json.loads(proc.stdout)
    status = data.get("status", {})
    cpu_pct: int | None = None
    for metric in status.get("currentMetrics") or []:
        if metric.get("type") == "Resource" and metric.get("resource", {}).get("name") == "cpu":
            cpu_pct = metric["resource"].get("current", {}).get("averageUtilization")
            break
    return {
        "ts_epoch": round(time.time(), 1),
        "current_replicas": int(status.get("currentReplicas", 0)),
        "desired_replicas": int(status.get("desiredReplicas", 0)),
        "cpu_utilization_pct": cpu_pct,
    }


async def query_prometheus_snapshot(prom_url: str) -> dict[str, Any]:
    """Query active gateway targets and the 4 golden PromQL SLA expressions."""
    out: dict[str, Any] = {"targets_up": 0, "scrape_urls": [], "promql": {}}
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            rt = await client.get(f"{prom_url.rstrip('/')}/api/v1/targets")
            rt.raise_for_status()
            active = rt.json()["data"]["activeTargets"]
            gw = [t for t in active if t["labels"].get("job") == "devdesk-gateway"]
            out["targets_up"] = sum(1 for t in gw if t["health"] == "up")
            out["scrape_urls"] = [t["scrapeUrl"] for t in gw]
        except Exception as exc:
            out["targets_error"] = str(exc)

        for name, expr in PROMQL_QUERIES.items():
            try:
                rq = await client.get(
                    f"{prom_url.rstrip('/')}/api/v1/query",
                    params={"query": expr},
                )
                rq.raise_for_status()
                results = rq.json()["data"]["result"]
                if results:
                    val = float(results[0]["value"][1])
                    out["promql"][name] = None if math.isnan(val) else round(val, 2)
                else:
                    out["promql"][name] = None
            except Exception as exc:
                out["promql"][name] = f"error: {exc}"
    return out


async def warm_up_hot_cache(client: httpx.AsyncClient, base_url: str) -> None:
    """Prime the 3 hot repeat prompts so Redis HIT behavior is measured from c=1."""
    url = f"{base_url.rstrip('/')}/v1/chat"
    for route, content in HOT_REPEAT_PROMPTS:
        payload = {
            "route": route,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content}],
        }
        await client.post(url, json=payload)


async def run_concurrency_stage(
    client: httpx.AsyncClient,
    *,
    base_url: str,
    concurrency: int,
    duration_sec: float,
    seed: int,
    namespace: str | None = "devdesk",
    poll_interval_sec: float = 5.0,
) -> dict[str, Any]:
    """Drive concurrent async POST /v1/chat traffic and optionally poll HPA state."""
    url = f"{base_url.rstrip('/')}/v1/chat"
    samples: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    seq_box = [seed * 10000]
    stop_event = asyncio.Event()
    t_start = time.monotonic()
    deadline = t_start + duration_sec

    async def worker(worker_id: int) -> None:
        rng = random.Random(seed * 100 + worker_id)
        while time.monotonic() < deadline:
            seq_box[0] += 1
            kind, payload = build_request_payload(seq_box[0], rng)
            t0 = time.perf_counter()
            try:
                resp = await client.post(url, json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    body = resp.json()
                    samples.append(
                        {
                            "ok": True,
                            "kind": kind,
                            "cache_hit": bool(body.get("cache_hit", False)),
                            "latency_ms": elapsed_ms,
                            "status": 200,
                        }
                    )
                else:
                    samples.append(
                        {
                            "ok": False,
                            "kind": kind,
                            "cache_hit": False,
                            "latency_ms": elapsed_ms,
                            "status": resp.status_code,
                        }
                    )
            except Exception:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                samples.append(
                    {
                        "ok": False,
                        "kind": kind,
                        "cache_hit": False,
                        "latency_ms": elapsed_ms,
                        "status": 0,
                    }
                )

    async def poller() -> None:
        while not stop_event.is_set():
            if namespace:
                snap = await asyncio.to_thread(snapshot_k8s_hpa, namespace)
                if snap is not None:
                    snap["elapsed_sec"] = round(time.monotonic() - t_start, 1)
                    timeline.append(snap)
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=poll_interval_sec)
            except TimeoutError:
                continue

    poll_task = asyncio.create_task(poller())
    await asyncio.gather(*(worker(i) for i in range(concurrency)))
    actual_duration = time.monotonic() - t_start
    stop_event.set()
    await poll_task

    if namespace:
        final_snap = await asyncio.to_thread(snapshot_k8s_hpa, namespace)
        if final_snap is not None:
            final_snap["elapsed_sec"] = round(actual_duration, 1)
            timeline.append(final_snap)

    return summarize_stage(
        concurrency=concurrency,
        duration_sec=actual_duration,
        samples=samples,
        hpa_timeline=timeline,
    )


def format_markdown_table(stages: list[dict[str, Any]]) -> str:
    """Format Gateway Scalability & SLA results in clean Markdown."""
    header = (
        "| Concurrency | Reqs | RPS | Cache HIT% | p50 ms | p95 ms | "
        "HIT p50 ms | MISS p50 ms | Err% | HPA Peak (Pods / CPU%) | SLA |"
    )
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"
    rows = [header, sep]
    for s in stages:
        cpu_str = f"{s['hpa_peak_cpu_pct']}%" if s["hpa_peak_cpu_pct"] is not None else "n/a"
        sla_str = "PASS" if s["sla_pass"] else "FAIL"
        rows.append(
            f"| {s['concurrency']} | {s['total_requests']} | {s['rps']:.2f} | "
            f"{s['cache_hit_pct']:.1f}% | {s['p50_ms']:.2f} | {s['p95_ms']:.2f} | "
            f"{s['hit_p50_ms']:.2f} | {s['miss_p50_ms']:.2f} | {s['error_rate_pct']:.2f}% | "
            f"{s['hpa_peak_replicas']} ({cpu_str}) | {sla_str} |"
        )
    return "\n".join(rows)


async def run_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full concurrency sweep and persist JSON results."""
    concurrencies = [int(c.strip()) for c in args.concurrencies.split(",") if c.strip()]
    limits = httpx.Limits(
        max_connections=max(concurrencies) * 2,
        max_keepalive_connections=max(concurrencies),
    )
    stages: list[dict[str, Any]] = []
    async with httpx.AsyncClient(timeout=30.0, limits=limits) as client:
        print(f"Warming up 3 hot repeat prompts against {args.base_url} ...")
        await warm_up_hot_cache(client, args.base_url)

        for idx, c in enumerate(concurrencies):
            dur = args.peak_duration_sec if idx == len(concurrencies) - 1 else args.duration_sec
            print(f"Running stage c={c} for {dur:.0f}s ...")
            stage = await run_concurrency_stage(
                client,
                base_url=args.base_url,
                concurrency=c,
                duration_sec=dur,
                seed=idx + 1,
                namespace=None if args.no_k8s else args.namespace,
            )
            stages.append(stage)
            print(
                f"  c={c}: reqs={stage['total_requests']} rps={stage['rps']} "
                f"hit={stage['cache_hit_pct']}% p95={stage['p95_ms']}ms "
                f"err={stage['error_rate_pct']}% peak_pods={stage['hpa_peak_replicas']} "
                f"peak_cpu={stage['hpa_peak_cpu_pct']}%"
            )

    prom_snapshot = await query_prometheus_snapshot(args.prom_url) if args.prom_url else {}
    report = {
        "base_url": args.base_url,
        "prom_url": args.prom_url,
        "workload_mix": {"repeat_hot_pct": 30, "shared_schema_pct": 50, "fresh_python_pct": 20},
        "upstream_note": "In-cluster mock-llm (120ms simulated GPU delay, $0) + real Redis & HPA",
        "sla_threshold": {"p95_ms_lt": 500.0, "error_rate_pct_lt": 1.0},
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stages": stages,
        "prometheus_snapshot": prom_snapshot,
    }

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved report to {out_path}")

    print("\n=== GATEWAY SCALABILITY & SLA ===")
    print(format_markdown_table(stages))
    if prom_snapshot:
        print("\n=== PROMETHEUS SNAPSHOT ===")
        print(json.dumps(prom_snapshot, indent=2))
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Async Gateway SLA & HPA load tester.")
    parser.add_argument("--base-url", default="http://127.0.0.1:30080")
    parser.add_argument("--prom-url", default="http://127.0.0.1:30090")
    parser.add_argument("--concurrencies", default="1,5,10,20")
    parser.add_argument("--duration-sec", type=float, default=25.0)
    parser.add_argument("--peak-duration-sec", type=float, default=45.0)
    parser.add_argument("--namespace", default="devdesk")
    parser.add_argument("--no-k8s", action="store_true")
    parser.add_argument("--output", default="docs/results/phase4_k8s_sla_report.json")
    return parser.parse_args()


def main() -> None:
    asyncio.run(run_sweep(parse_args()))


if __name__ == "__main__":
    main()
