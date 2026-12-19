"""Offline CPU unit tests for `benchmarks/benchmark_serving.py`."""

from benchmarks.benchmark_serving import (
    PREFIX_HIT_METRIC,
    PREFIX_QUERY_METRIC,
    RequestMetric,
    build_prefix_cases,
    build_sweep_cases,
    parse_prometheus_counters,
    percentile,
    summarize_wave,
)


def test_percentile_interpolation_and_empty() -> None:
    """Linear percentile handles empty lists, single values, p50, and p95."""
    assert percentile([], 95) == 0.0
    assert percentile([42.0], 50) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50) == 25.0
    assert round(percentile([10.0, 20.0, 30.0, 40.0], 95), 2) == 38.5


def test_parse_prometheus_counters_reads_real_vllm_metrics() -> None:
    """Prometheus parser sums vLLM prefix cache counters and ignores comments."""
    sample = "\n".join(
        [
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries.",
            "# TYPE vllm:prefix_cache_queries_total counter",
            'vllm:num_requests_running{engine="0",model_name="qwen3-4b-base"} 0.0',
            'vllm:prefix_cache_queries_total{engine="0",model_name="qwen3-4b-base"} 566.0',
            'vllm:prefix_cache_hits_total{engine="0",model_name="qwen3-4b-base"} 450.0',
        ]
    )
    parsed = parse_prometheus_counters(sample)
    assert parsed[PREFIX_QUERY_METRIC] == 566.0
    assert parsed[PREFIX_HIT_METRIC] == 450.0


def test_summarize_wave_computes_throughput_cost_and_prefix_hit_rate() -> None:
    """Wave summary computes latency percentiles, $/1M tokens, JSON%, and hit rate."""
    rows = [
        RequestMetric("sql", True, True, 0.2, 1.2, 300, 51),
        RequestMetric("python", True, True, 0.4, 2.4, 300, 101),
    ]
    before = {PREFIX_QUERY_METRIC: 100.0, PREFIX_HIT_METRIC: 50.0}
    after = {PREFIX_QUERY_METRIC: 700.0, PREFIX_HIT_METRIC: 530.0}
    summary = summarize_wave(2, 2.0, rows, 1.10, before, after)

    assert summary["success_count"] == 2
    assert summary["success_rate_pct"] == 100.0
    assert summary["json_valid_pct"] == 100.0
    assert summary["p50_ttft_ms"] == 300.0
    assert summary["p95_ttft_ms"] == 390.0
    assert summary["p50_tpot_ms"] == 20.0
    assert summary["total_output_tokens"] == 152
    assert summary["output_tok_per_sec"] == 76.0
    assert summary["cost_per_1m_tokens_usd"] == 4.0205
    assert summary["prefix_cache_queries_delta"] == 600.0
    assert summary["prefix_cache_hits_delta"] == 480.0
    assert summary["prefix_cache_hit_pct"] == 80.0


def test_build_prefix_and_sweep_cases_preserve_schema_first_and_multilora() -> None:
    """Prefix cases place shared <schema> before <question>; sweep alternates LoRAs."""
    prefix_cases = build_prefix_cases()
    assert len(prefix_cases) == 11
    schemas: set[str] = set()
    for case in prefix_cases:
        payload = case["payload"]
        assert payload["model"] == "sql-copilot-lora"
        assert "guided_json" in payload
        user_msg = payload["messages"][1]["content"]
        assert user_msg.index("<schema>") < user_msg.index("<question>")
        schemas.add(user_msg.split("</schema>", 1)[0])
    assert len(schemas) == 1

    sweep_cases = build_sweep_cases(6)
    assert [c["payload"]["model"] for c in sweep_cases] == [
        "sql-copilot-lora",
        "python-code-lora",
    ] * 3
    for case in sweep_cases:
        assert "guided_json" in case["payload"]
        assert case["payload"]["stream"] is True
