# DevDesk-AI

This is a learning project built to understand the end-to-end LLMOps workflow on a private SQL and Python assistant (`Qwen/Qwen3-4B-Instruct-2507`). It covers dataset prep, LoRA fine-tuning, vLLM serving, an async FastAPI gateway with Redis caching and guardrails, and local Kubernetes autoscaling.

## Tech stack

- Model and training: `Qwen3-4B-Instruct-2507`, Unsloth, TRL, PEFT, Modal GPU
- Evaluation and tracking: SQLite EX%, EvalPlus `MBPP+`, Kaggle `2x T4`, MLflow
- Serving: vLLM Multi-LoRA (`xgrammar`, prefix caching) on Modal, Ollama `qwen3:1.7b` locally
- Gateway and UI: FastAPI (`async`), `langchain-openai`, `redis.asyncio`, Pydantic v2, `sqlparse`, Python AST, Gradio
- Containers and K8s: Docker (multi-stage, `uv`), `kind`, Kubernetes HPA, Prometheus, `kubeconform`

## Repository layout

```text
backend/        Async FastAPI gateway, Redis cache, guardrails, evals, Dockerfile
frontend/       Gradio demo UI (optional ui group)
training/       Dataset prep, LoRA training, Modal runner with spend guard
modal_serving/  Modal vLLM Multi-LoRA server
benchmarks/     vLLM streaming benchmark and gateway SLA load tester
configs/        YAML prompts, training profiles, routing config
deploy/         Local kind manifests and Prometheus scrape config
docs/           Runbook, screenshots, JSON benchmark reports
notebooks/      Evaluation results notebook
scripts/        Kaggle eval runner, report exporter, vLLM smoke test
tests/          Offline unit and async API tests
```

![DevDesk-AI Gradio UI](docs/images/gradio_ui_demo.png)

## Architecture

```mermaid
%%{init: {'theme': 'dark', 'flowchart': {'htmlLabels': true, 'padding': 18, 'nodeSpacing': 50, 'rankSpacing': 55, 'wrappingWidth': 260}, 'themeVariables': {'darkMode': true, 'background': '#18181b', 'primaryTextColor': '#ffffff', 'fontSize': '14px'}}}%%
flowchart TD
    UI["Client or Gradio UI<br/>POST /v1/chat"]
    GW["FastAPI Gateway (async)<br/>HPA 1 to 3 Pods on kind"]
    RC["Redis L1 Cache<br/>SHA-256 key, temp=0"]
    RT["Route Classifier<br/>sql_copilot / python_code"]
    LLM["vLLM Multi-LoRA (Modal)<br/>or Ollama qwen3:1.7b"]
    GR["Contract and Guardrails<br/>sqlparse + LIMIT 1000 / AST"]
    PM["Prometheus /metrics<br/>Headless DNS scrape"]

    UI -- "HTTP JSON" --> GW
    GW -- "1. Check cache" --> RC
    RC -- "Hit (< 4 ms)" --> GW
    RC -- "Miss" --> RT
    RT -- "2. adapter + schema" --> LLM
    LLM -- "3. Strict JSON" --> GR
    GR -- "422 if blocked" --> GW
    GR -- "Pass + cache set" --> RC
    GW -. "scrape 10s" .-> PM

    classDef ioNode fill:#102238,stroke:#3b82f6,stroke-width:2px,color:#ffffff
    classDef coreNode fill:#142918,stroke:#22c55e,stroke-width:2px,color:#ffffff
    classDef warnNode fill:#2b2010,stroke:#f59e0b,stroke-width:2px,color:#ffffff
    classDef mathNode fill:#2a1940,stroke:#c084fc,stroke-width:2px,color:#ffffff

    class UI,GW ioNode
    class RC,LLM,PM coreNode
    class RT mathNode
    class GR warnNode
```

When `temperature` is `0`, the gateway checks Redis before calling the router or the model. Cache misses pick `sql_copilot` or `python_code`, ask for structured JSON, and run Pydantic plus guardrail checks (`sqlparse` with `LIMIT 1000` for SQL, AST checks for Python).

## Requirements

- Offline tests and gateway: Python 3.12+, `uv` (no GPU needed)
- Local CPU demo (optional): `Ollama` with `qwen3:1.7b` (~1.2 GB RAM)
- Local Kubernetes (optional): Docker, `kind`, `kubectl`, `kubeconform`
- Cloud training, eval, and serving (optional): Modal (`HF_TOKEN`), Kaggle (`2x T4` free tier)

## Quick start

Install and run offline checks:

```bash
git clone https://github.com/nhminhnhat/devdesk-llmops.git
cd devdesk-llmops
uv sync
cp .env.example .env
make check
```

Run locally with Ollama (UI at `:7860`, API at `:8080`):

```bash
ollama pull qwen3:1.7b
make serve-gateway     # terminal 1
make serve-ui          # terminal 2
```

Quick API check:

```bash
curl -s http://127.0.0.1:8080/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"route":"sql_copilot","temperature":0,"messages":[{"role":"user","content":"Schema: CREATE TABLE users (id INT, name TEXT). Query: List all user names."}]}'
```

Run on local `kind` (Gateway `:30080`, Prometheus `:30090`):

```bash
make docker-build
make k8s-validate
make k8s-up
make load-test CONCURRENCIES=10 LOAD_SEC=30
make k8s-down
```

Full cloud commands (Modal train, Kaggle eval, MLflow, Modal vLLM): [docs/RUNBOOK.md](docs/RUNBOOK.md) or `make help`.

## Benchmark results

All numbers come from `docs/results/*.json`.

### Model quality (300 samples per skill, Kaggle `2x T4`)

SQL uses `gretelai/synthetic_text_to_sql` (300 total, 235 with rows):

| Model | Strict JSON | EX% (all 300) | EX% (populated 235) | Avg output tokens |
|---|---:|---:|---:|---:|
| `Qwen3-4B-Instruct-2507` (FP16 base) | 100.00% | 73.00% | 69.79% | 49.73 |
| `Qwen2.5-Coder-7B-Instruct` (4-bit) | 99.67% | 70.33% | 65.96% | 55.30 |
| `Qwen3-4B` + LoRA (`sql-copilot-lora`) | 99.67% | 74.00% | 71.49% | 47.95 |

Python uses `evalplus/mbppplus` (300 tasks in a `stdin` sandbox):

| Model | Strict JSON | Strict MBPP Base | Strict MBPP+ | Relaxed MBPP+ |
|---|---:|---:|---:|---:|
| `Qwen3-4B-Instruct-2507` (FP16 base) | 21.67% | 17.33% | 15.33% | 54.00% |
| `Qwen2.5-Coder-7B-Instruct` (4-bit) | 0.00% | 0.00% | 0.00% | 29.33% |
| `Qwen3-4B` + LoRA (`python-code-lora`) | 99.67% | 71.67% | 62.00% | 62.67% |

`Qwen2.5-Coder-7B` wrapped all 300 Python outputs in markdown fences, so strict JSON fell to 0.00%. At serving time, vLLM `guided_json` (`xgrammar`) closes the remaining 0.33% gap.

### Serving efficiency (Modal vLLM Multi-LoRA, `guided_json`)

On `A10G`, prefix caching across 10 SQL requests with the same 8-table schema (~900 tokens) hit 97.38%. Median TTFT dropped from 686.29 to 450.33 ms (-34.4%), and p95 TTFT dropped from 1158.69 to 456.30 ms (-60.6%). Those timings were measured from Vietnam to `us-east`, so they include roughly 250-300 ms of network RTT.

At concurrency `10` (20 mixed requests across both adapters):

| GPU profile | Hourly rate | Throughput | p50 TPOT | Valid JSON | Cost / 1M output tokens |
|---|---:|---:|---:|---:|---:|
| `T4` 4-bit (FP16 compute) | $0.59/hr | 31.13 tok/s | 293.41 ms | 90.0% | $5.26 |
| `A10G` BF16 | $1.10/hr | 233.51 tok/s | 24.25 ms | 100.0% | $1.31 |

`A10G` ran 7.5x faster, had 12.1x lower p50 TPOT, and cost 4.02x less per million output tokens than `T4`.

### Gateway scalability and SLA (`kind`, real Redis and HPA)

The load test sent 6,839 mixed requests against a 120 ms mock LLM with 0.00% errors (SLA: `p95 < 500 ms`, `errors < 1%`):

| Concurrency | RPS | Cache hit | p95 latency | Hit p50 | Peak Pods (CPU) | SLA |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 10.78 | 32.6% | 142.06 ms | 3.91 ms | 1 (54%) | Pass |
| 5 | 36.46 | 30.2% | 217.95 ms | 7.53 ms | 2 (194%) | Pass |
| 10 | 59.29 | 31.1% | 349.93 ms | 8.77 ms | 3 (206%) | Pass |
| 20 | 91.76 | 30.4% | 595.72 ms | 11.57 ms | 3 (276%) | Fail |

HPA scaled the gateway from 1 to 3 Pods, and Prometheus found all 3 through headless DNS. At concurrency `20`, all 3 Pods hit their 300m CPU cap while cache hits stayed near 11.6 ms.

![Prometheus scraping 3 gateway pods](docs/images/prometheus_targets.png)

In a live smoke test on Modal `A10G`, a SQL miss took 2964.85 ms vs 1.52 ms on a hit, a Python miss took 6551.99 ms vs 0.19 ms on a hit, and `DROP TABLE`/`DELETE` returned HTTP 422.

## Design notes

- `Qwen3-4B-Instruct-2507` works cleanly with vLLM Multi-LoRA, unlike the hybrid attention layers in `Qwen3.5-4B`.
- `A10G` beats `T4` on cost per token at 10 users and skips the lower memory bandwidth of `L4` (300 GB/s) or idle cost of `A100`.
- `redis.asyncio` handles `POST /v1/chat` caching with SHA-256 keys and a `CACHE_NAMESPACE` prefix, so bumping the version clears old outputs without `FLUSHDB`.
- Each Kubernetes Pod runs one `uvicorn` worker so Prometheus counters stay monotonic while HPA scales the replicas.
- The `kind` load test uses a 120 ms mock LLM to test gateway CPU, Redis, and HPA for free, while real GPU numbers are measured on Modal.
