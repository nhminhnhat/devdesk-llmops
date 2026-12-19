"""Smoke-test a live vLLM OpenAI-compatible server for models, guided_json LoRAs, and metrics."""

from __future__ import annotations

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models.contracts import PythonResponse, SQLResponse  # noqa: E402
from training.prepare_data import load_prompt_config, render_system_prompt  # noqa: E402

REQUIRED_MODELS = {"qwen3-4b-base", "sql-copilot-lora", "python-code-lora"}
METRIC_PREFIXES = (
    "vllm:num_requests_",
    "vllm:kv_cache_usage_perc",
    "vllm:gpu_cache_usage_perc",
    "vllm:prefix_cache_",
)
RETRYABLE_HTTP_CODES = {502, 503, 504}

SAMPLE_SQL_SCHEMA = """CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    total_amount REAL NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);"""
SAMPLE_SQL_QUESTION = "Return the top 5 customers by total amount for paid orders."

SAMPLE_PY_TASK = (
    "Write a Python function `moving_average(values, window)` that returns a list of "
    "sliding-window arithmetic means rounded to 2 decimal places."
)
SAMPLE_PY_EXAMPLE = "assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]"


def _http_request(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: int = 300,
) -> tuple[int, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def _wait_for_models(base_url: str, timeout: int) -> tuple[list[str], float]:
    url = f"{base_url}/v1/models"
    start = time.monotonic()
    deadline = start + timeout
    last_error = "no response yet"
    while time.monotonic() < deadline:
        remaining = max(5, int(deadline - time.monotonic()))
        try:
            status, body = _http_request(url, timeout=min(60, remaining))
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException) as exc:
            last_error = str(getattr(exc, "reason", exc))
            elapsed = time.monotonic() - start
            print(
                f"      waiting for vLLM startup... ({elapsed:.0f}s/{timeout}s: {last_error})",
                flush=True,
            )
            time.sleep(2)
            continue
        if status == 200:
            data = json.loads(body).get("data", [])
            ids = [str(item["id"]) for item in data if "id" in item]
            return ids, round(time.monotonic() - start, 2)
        last_error = f"HTTP {status}: {body[:200]}"
        if status not in RETRYABLE_HTTP_CODES:
            raise SystemExit(f"[1/4] FAIL GET /v1/models -> {last_error}")
        time.sleep(5)
    raise SystemExit(f"[1/4] FAIL timed out after {timeout}s waiting for {url} ({last_error})")


def _chat_completion(
    base_url: str,
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    json_schema: dict[str, Any],
    max_tokens: int,
) -> tuple[str, float, dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "guided_json": json_schema,
    }
    start = time.monotonic()
    status, body = _http_request(f"{base_url}/v1/chat/completions", payload=payload, timeout=180)
    elapsed = round(time.monotonic() - start, 2)
    if status != 200:
        raise SystemExit(f"FAIL POST /v1/chat/completions ({model}) -> HTTP {status}: {body[:400]}")
    parsed = json.loads(body)
    content = parsed["choices"][0]["message"]["content"]
    usage = parsed.get("usage", {})
    return content, elapsed, usage


def run_smoke(base_url: str, timeout: int) -> None:
    """Execute 4 live checks against a Modal vLLM endpoint."""
    normalized = base_url.rstrip("/")
    prompts = load_prompt_config(REPO_ROOT / "configs/prompts.yaml")["skills"]

    model_ids, boot_sec = _wait_for_models(normalized, timeout)
    missing = sorted(REQUIRED_MODELS - set(model_ids))
    if missing:
        raise SystemExit(f"[1/4] FAIL missing models {missing}; got {model_ids}")
    print(f"[1/4] OK /v1/models ({boot_sec}s): {model_ids}")

    sql_cfg = prompts["sql_copilot"]
    sql_user = sql_cfg["user_template"].format(
        schema=SAMPLE_SQL_SCHEMA,
        question=SAMPLE_SQL_QUESTION,
    )
    sql_raw, sql_sec, sql_usage = _chat_completion(
        normalized,
        model="sql-copilot-lora",
        system_prompt=render_system_prompt(sql_cfg),
        user_prompt=sql_user,
        json_schema=SQLResponse.model_json_schema(),
        max_tokens=160,
    )
    sql_obj = SQLResponse.model_validate_json(sql_raw)
    print(f"[2/4] OK sql-copilot-lora ({sql_sec}s, usage={sql_usage}):")
    print(f"      {sql_obj.model_dump_json()}")

    py_cfg = prompts["python_code"]
    py_user = py_cfg["user_template_with_example"].format(
        task=SAMPLE_PY_TASK,
        example_test=SAMPLE_PY_EXAMPLE,
    )
    py_raw, py_sec, py_usage = _chat_completion(
        normalized,
        model="python-code-lora",
        system_prompt=render_system_prompt(py_cfg),
        user_prompt=py_user,
        json_schema=PythonResponse.model_json_schema(),
        max_tokens=240,
    )
    py_obj = PythonResponse.model_validate_json(py_raw)
    preview = py_obj.code.splitlines()[0] if py_obj.code else ""
    print(f"[3/4] OK python-code-lora ({py_sec}s, usage={py_usage}):")
    print(f"      summary={py_obj.summary!r} | first_line={preview!r}")

    status, metrics_body = _http_request(f"{normalized}/metrics", timeout=30)
    if status != 200:
        raise SystemExit(f"[4/4] FAIL GET /metrics -> HTTP {status}: {metrics_body[:200]}")
    matched = [
        line
        for line in metrics_body.splitlines()
        if line and not line.startswith("#") and line.startswith(METRIC_PREFIXES)
    ]
    if not matched:
        raise SystemExit("[4/4] FAIL /metrics returned 200 but no expected vllm:* metrics found")
    print(f"[4/4] OK /metrics ({len(matched)} matched lines, showing up to 8):")
    for line in matched[:8]:
        print(f"      {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test live Modal vLLM server.")
    parser.add_argument("--base-url", required=True, help="Base HTTPS URL of Modal vLLM server.")
    parser.add_argument("--timeout", type=int, default=360, help="Startup wait timeout in seconds.")
    args = parser.parse_args()
    run_smoke(args.base_url, args.timeout)


if __name__ == "__main__":
    main()
