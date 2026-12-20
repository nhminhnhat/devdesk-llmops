"""Offline unit tests for `frontend/app.py` helpers (no Gradio import, no live server)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
import yaml

from frontend.app import (
    PYTHON_EXAMPLE_LABELS,
    PYTHON_EXAMPLES,
    SQL_EXAMPLE_LABELS,
    SQL_EXAMPLES,
    call_gateway,
    check_gateway_health,
    format_python_prompt,
    format_sql_prompt,
    format_status_markdown,
)

PROMPTS_PATH = Path(__file__).resolve().parent.parent / "configs" / "prompts.yaml"


def _load_prompts() -> dict:
    return yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))


def test_format_sql_prompt_matches_prompts_yaml() -> None:
    prompts = _load_prompts()
    schema = "CREATE TABLE orders (id INT, status TEXT);"
    question = "List paid orders."
    expected = prompts["skills"]["sql_copilot"]["user_template"].format(
        schema=schema, question=question
    ).strip()
    assert format_sql_prompt(schema, question) == expected

    with pytest.raises(ValueError):
        format_sql_prompt("   ", question)
    with pytest.raises(ValueError):
        format_sql_prompt(schema, "")


def test_format_python_prompt_matches_prompts_yaml() -> None:
    prompts = _load_prompts()
    py_cfg = prompts["skills"]["python_code"]
    task = "Write add(a, b)."
    example = "assert add(1, 2) == 3"

    expected_plain = py_cfg["user_template"].format(task=task).strip()
    expected_with_ex = py_cfg["user_template_with_example"].format(
        task=task, example_test=example
    ).strip()

    assert format_python_prompt(task) == expected_plain
    assert format_python_prompt(task, example) == expected_with_ex

    with pytest.raises(ValueError):
        format_python_prompt("   ")


def test_check_gateway_health_ok_and_unreachable() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert str(request.url) == "http://127.0.0.1:8080/health"
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "active_provider": "ollama_local",
                "cache_backend": "InMemoryCacheBackend",
                "cache_namespace": "devdesk:v1:lora-v2",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        msg = check_gateway_health("http://127.0.0.1:8080/", client=client)
    assert "OK" in msg
    assert "ollama_local" in msg
    assert "InMemoryCacheBackend" in msg
    assert "devdesk:v1:lora-v2" in msg

    def down_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(down_handler)) as client:
        err_msg = check_gateway_health("http://127.0.0.1:8080", client=client)
    assert "Cannot connect" in err_msg


def test_call_gateway_success_and_status_markdown() -> None:
    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == "http://127.0.0.1:8080/v1/chat"
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "route": "sql_copilot",
                "provider": "modal_vllm",
                "model": "sql-copilot-lora",
                "payload": {
                    "sql": "SELECT * FROM orders LIMIT 1000",
                    "tables_used": ["orders"],
                    "is_read_only": True,
                },
                "cache_hit": False,
                "cache_namespace": "devdesk:v1:lora-v2",
                "latency_ms": 412.5,
                "guardrail": {
                    "passed": True,
                    "blocked_reason": None,
                    "warnings": ["Auto-appended LIMIT 1000."],
                    "rewritten": True,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        data, err = call_gateway(
            gateway_url="http://127.0.0.1:8080",
            user_content="<schema>...</schema>\n\n<question>...</question>",
            route="sql_copilot",
            temperature=0.0,
            client=client,
        )

    assert err is None
    assert data is not None
    assert captured == [
        {
            "messages": [
                {"role": "user", "content": "<schema>...</schema>\n\n<question>...</question>"}
            ],
            "route": "sql_copilot",
            "temperature": 0.0,
        }
    ]

    miss_md = format_status_markdown(data)
    assert "`sql_copilot`" in miss_md
    assert "`modal_vllm` / `sql-copilot-lora`" in miss_md
    assert "`MISS`" in miss_md
    assert "`412.5 ms`" in miss_md
    assert "`passed (rewritten)`" in miss_md
    assert "Auto-appended LIMIT 1000." in miss_md
    assert "`orders`" in miss_md

    hit_md = format_status_markdown({**data, "cache_hit": True, "latency_ms": 1.8})
    assert "`HIT`" in hit_md
    assert "`1.8 ms`" in hit_md


def test_call_gateway_error_handling() -> None:
    def blocked_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "detail": {
                    "error": "guardrail_blocked",
                    "route": "sql_copilot",
                    "reason": "Forbidden SQL keyword: DROP",
                }
            },
        )

    def upstream_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"detail": "Upstream LLM call failed: timeout"})

    def connect_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(blocked_handler)) as client:
        data, err = call_gateway(
            gateway_url="http://127.0.0.1:8080",
            user_content="test",
            route="sql_copilot",
            temperature=0.0,
            client=client,
        )
    assert data is None
    assert err is not None
    assert "422" in err and "Guardrail blocked" in err and "DROP" in err

    with httpx.Client(transport=httpx.MockTransport(upstream_handler)) as client:
        data, err = call_gateway(
            gateway_url="http://127.0.0.1:8080",
            user_content="test",
            route="python_code",
            temperature=0.0,
            client=client,
        )
    assert data is None
    assert err is not None
    assert "502" in err and "timeout" in err

    with httpx.Client(transport=httpx.MockTransport(connect_err_handler)) as client:
        data, err = call_gateway(
            gateway_url="http://127.0.0.1:8080",
            user_content="test",
            route="auto",
            temperature=0.0,
            client=client,
        )
    assert data is None
    assert err is not None
    assert "Cannot connect" in err


def test_example_presets_have_matching_clean_labels() -> None:
    assert len(SQL_EXAMPLES) == len(SQL_EXAMPLE_LABELS) == 5
    assert len(PYTHON_EXAMPLES) == len(PYTHON_EXAMPLE_LABELS) == 5
    for label in [*SQL_EXAMPLE_LABELS, *PYTHON_EXAMPLE_LABELS]:
        assert "—" not in label
        assert not re.search(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", label)
