# Runbook

See [README.md](../README.md) for the overview and results, or run `make help` for all targets.

## Setup

```bash
uv sync
cp .env.example .env

# Optional: Modal (needs HF_TOKEN in .env)
uv tool install --with python-dotenv --with pyyaml modal
modal setup
modal secret create devdesk-secrets --from-dotenv .env --force

# Optional: Kaggle eval -> set KAGGLE_USERNAME, KAGGLE_API_TOKEN in .env
```

## 1. Local (Ollama)

```bash
make check
ollama pull qwen3:1.7b
make serve-gateway     # :8080
make serve-ui          # :7860 (2nd terminal)
```

## 2. Docker & kind

```bash
make docker-build
make k8s-validate
make k8s-up            # Gateway :30080, Prometheus :30090
make k8s-status
make load-test CONCURRENCIES=10 LOAD_SEC=30
make k8s-down          # free RAM
```

## 3. Data & LoRA train (Modal)

```bash
make data MODE=full
make dry SKILL=sql MODE=full
make smoke SKILL=sql
make full SKILL=sql HF_REPO=<hf_user>/devdesk-sql-copilot-lora
# Repeat smoke/full with SKILL=python
modal volume ls devdesk-train-outputs
```

## 4. Eval & MLflow (Kaggle 2x T4)

```bash
make eval-smoke
make eval-full
make eval-watch
make eval-report
make mlflow            # :5000
```

## 5. vLLM serve & benchmark (Modal)

```bash
make serve-vllm VLLM_GPU=a10g PREFIX_CACHING=1
make smoke-vllm VLLM_URL=https://your-endpoint.modal.run
make bench-vllm VLLM_URL=https://your-endpoint.modal.run VLLM_GPU=a10g SCENARIO=sweep
modal app list
modal app stop <app_id>
```
