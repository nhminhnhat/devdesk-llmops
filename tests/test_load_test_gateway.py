"""Offline unit tests for benchmarks/load_test_gateway.py."""

import random
from collections import Counter

from benchmarks.load_test_gateway import (
    HOT_REPEAT_PROMPTS,
    build_request_payload,
    percentile,
    summarize_stage,
)


def test_workload_mix_ratios() -> None:
    rng = random.Random(42)
    counts: Counter[str] = Counter()
    repeat_contents: set[str] = set()
    for seq in range(1000):
        kind, payload = build_request_payload(seq, rng)
        counts[kind] += 1
        assert payload["temperature"] == 0.0
        assert payload["route"] in {"sql_copilot", "python_code"}
        if kind == "repeat":
            repeat_contents.add(payload["messages"][0]["content"])

    assert 240 <= counts["repeat"] <= 360
    assert 440 <= counts["shared_schema"] <= 560
    assert 140 <= counts["fresh"] <= 260
    assert len(repeat_contents) == len(HOT_REPEAT_PROMPTS)


def test_percentile_calculation() -> None:
    assert percentile([], 0.95) == 0.0
    assert percentile([12.5], 0.50) == 12.5
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 0.50) == 30.0
    assert percentile(values, 0.95) == 48.0
    assert percentile(values, 0.0) == 10.0
    assert percentile(values, 1.0) == 50.0


def test_summarize_stage_sla_pass_and_fail() -> None:
    samples = [
        {"ok": True, "cache_hit": True, "latency_ms": 4.0},
        {"ok": True, "cache_hit": True, "latency_ms": 6.0},
        {"ok": True, "cache_hit": False, "latency_ms": 140.0},
        {"ok": True, "cache_hit": False, "latency_ms": 160.0},
    ]
    row = summarize_stage(
        concurrency=5,
        duration_sec=2.0,
        samples=samples,
        hpa_timeline=[
            {"current_replicas": 1, "cpu_utilization_pct": 40},
            {"current_replicas": 3, "cpu_utilization_pct": 85},
        ],
    )
    assert row["total_requests"] == 4
    assert row["ok_requests"] == 4
    assert row["error_rate_pct"] == 0.0
    assert row["rps"] == 2.0
    assert row["cache_hit_pct"] == 50.0
    assert row["hit_p50_ms"] == 5.0
    assert row["miss_p50_ms"] == 150.0
    assert row["hpa_peak_replicas"] == 3
    assert row["hpa_peak_cpu_pct"] == 85
    assert row["sla_pass"] is True

    bad_row = summarize_stage(
        concurrency=20,
        duration_sec=1.0,
        samples=[{"ok": False, "cache_hit": False, "latency_ms": 600.0}],
    )
    assert bad_row["error_rate_pct"] == 100.0
    assert bad_row["sla_pass"] is False
