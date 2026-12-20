.PHONY: help check types data preflight dry smoke full eval-smoke eval-full eval-watch eval-ps eval-logs eval-report mlflow serve-vllm smoke-vllm bench-vllm serve-gateway serve-ui docker-build docker-run k8s-validate k8s-up k8s-status k8s-down load-test
.DEFAULT_GOAL := help

SKILL ?= sql
MODE ?= smoke
GPU ?=
HF_REPO ?=
VLLM_GPU ?= a10g
PREFIX_CACHING ?= 1
VLLM_URL ?=
SCENARIO ?= sweep
BENCH_OUT ?=
IMAGE_TAG ?= devdesk-gateway:local
KIND_CLUSTER ?= devdesk
export PATH := $(HOME)/.local/bin:$(PATH)
GPU_FLAG := $(if $(GPU),--gpu $(GPU),)
HF_REPO_FLAG := $(if $(HF_REPO),--hf-repo-id $(HF_REPO),)
REPO_ROOT := $(CURDIR)

help: ## Show available Phase 1 & Phase 2 dev/debug targets
	@awk 'BEGIN {FS = ":.*## "; print "Usage: make <target> [SKILL=sql|python] [GPU=a100|a10g|t4] [HF_REPO=user/repo] [VLLM_GPU=a10g|t4|a100] [VLLM_URL=https://...]\n"} /^[a-zA-Z0-9_-]+:.*## / {printf "  %-13s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check: ## Run ruff lint, pytest, and CWD=/tmp auto-import gate ($0)
	@echo "[1/3] Ruff lint..."
	uv run ruff check backend/ frontend/ training/ modal_serving/ benchmarks/ tests/ scripts/
	@echo "[2/3] Pytest..."
	uv run pytest -q
	@echo "[3/3] CWD=/tmp auto-import check..."
	@(cd /tmp && PYTHONPATH="$(REPO_ROOT)" "$(REPO_ROOT)/.venv/bin/python" -c "import importlib; from pathlib import Path; repo = Path('$(REPO_ROOT)'); mods = sorted(p.relative_to(repo).with_suffix('').as_posix().replace('/', '.') for pkg in ('backend', 'training', 'modal_serving') for p in (repo / pkg).rglob('*.py') if p.name != '__init__.py' and '__pycache__' not in p.parts); [importlib.import_module(m) for m in mods]; print(f'CWD=/tmp import OK ({len(mods)} modules)')")

types: ## Run zero-test static type check with pyright ($0)
	uvx pyright backend/ training/

data: ## Build processed train/val/test datasets (MODE=smoke|full, $0)
	uv run python -m training.prepare_data --mode $(MODE)

preflight: check ## Run local gate + Modal CPU container check (~$0.0003)
	modal run training/modal_runner.py --skill $(SKILL) --mode $(MODE) --preflight

dry: check ## Run local gate + Modal Cost Guard dry-run ($0)
	modal run training/modal_runner.py --skill $(SKILL) --mode $(MODE) $(GPU_FLAG) --dry-run

smoke: check ## Run local gate + preflight + Modal smoke (YAML default: a10g)
	modal run training/modal_runner.py --skill $(SKILL) --mode smoke --preflight
	modal run training/modal_runner.py --skill $(SKILL) --mode smoke $(GPU_FLAG)

full: check ## Run local gate + preflight + Modal full (YAML default: a100)
	modal run training/modal_runner.py --skill $(SKILL) --mode full --preflight
	modal run training/modal_runner.py --skill $(SKILL) --mode full $(GPU_FLAG) $(HF_REPO_FLAG)

eval-smoke: check ## Run local gate + Kaggle 2x T4 10-sample LoRA smoke
	uv run python scripts/kaggle_eval.py push --limit 10 --pairs lora --wait

eval-full: check ## Run local gate + Kaggle 2x T4 full 300-sample eval (Table 1)
	uv run python scripts/kaggle_eval.py push --wait

eval-watch: ## Watch active Kaggle kernel with live spinner and auto-pull on completion
	uv run python scripts/kaggle_eval.py watch

eval-ps: ## Show Kaggle kernel status, recent runs, and weekly GPU quota
	uv run python scripts/kaggle_eval.py ps

eval-logs: ## Print clean stderr traceback lines from Kaggle kernel logs via jq
	uv run python scripts/kaggle_eval.py logs | jq -r '.[] | select(.stream_name=="stderr") | .data'

eval-report: ## Recompute Table 1 JSON report + Python forensics and log to MLflow ($0)
	uv run python scripts/report_eval.py --export-json docs/results/phase1_eval_report.json --log-mlflow

mlflow: ## Launch Local MLflow UI on http://127.0.0.1:5000 ($0)
	uv run mlflow ui

serve-vllm: check ## Launch ephemeral Modal vLLM server (VLLM_GPU=a10g|t4|a100, PREFIX_CACHING=1|0)
	DEVDESK_VLLM_GPU=$(VLLM_GPU) DEVDESK_PREFIX_CACHING=$(PREFIX_CACHING) modal serve modal_serving/vllm_server.py

smoke-vllm: ## Smoke-test live vLLM /v1/models, guided_json LoRAs, and /metrics (VLLM_URL=https://...)
	@test -n "$(VLLM_URL)" || (echo "Usage: make smoke-vllm VLLM_URL=https://...modal.run" && exit 1)
	uv run python scripts/smoke_vllm.py --base-url "$(VLLM_URL)"

bench-vllm: ## Run streaming TTFT/TPOT/cost benchmark (VLLM_URL=... VLLM_GPU=a10g|t4 SCENARIO=prefix|sweep PREFIX_CACHING=1|0)
	@test -n "$(VLLM_URL)" || (echo "Usage: make bench-vllm VLLM_URL=https://...modal.run VLLM_GPU=a10g SCENARIO=prefix|sweep" && exit 1)
	uv run python benchmarks/benchmark_serving.py \
		--base-url "$(VLLM_URL)" \
		--gpu-profile "$(VLLM_GPU)" \
		--scenario "$(SCENARIO)" \
		--prefix-caching "$(if $(filter 0,$(PREFIX_CACHING)),off,on)" \
		--output "$(if $(BENCH_OUT),$(BENCH_OUT),benchmarks/results/$(VLLM_GPU)_$(SCENARIO)_pc$(PREFIX_CACHING).json)"

serve-gateway: ## Run local async FastAPI Gateway on http://127.0.0.1:8080
	uv run uvicorn backend.main:app --host 0.0.0.0 --port 8080 --reload

serve-ui: ## Launch minimal Gradio demo UI on http://127.0.0.1:7860
	uv run --group ui python frontend/app.py

docker-build: ## Build slim multi-stage Gateway Docker image (IMAGE_TAG=devdesk-gateway:local)
	docker build -f backend/Dockerfile -t $(IMAGE_TAG) .

docker-run: ## Run Gateway Docker container on http://127.0.0.1:8080 (loads .env if present)
	docker run --rm -p 8080:8080 $(if $(wildcard .env),--env-file .env,) $(IMAGE_TAG)

k8s-validate: ## Validate local-kind K8s manifests with kubeconform -strict
	kubeconform -strict -summary deploy/k8s/local-kind/0*.yaml

k8s-up: ## Boot local kind cluster, metrics-server, load Gateway image, and apply manifests
	@kind get clusters | grep -qx "$(KIND_CLUSTER)" || kind create cluster --config deploy/k8s/local-kind/kind-config.yaml --wait 120s
	kind load docker-image $(IMAGE_TAG) --name $(KIND_CLUSTER)
	kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
	@kubectl get deployment metrics-server -n kube-system -o jsonpath='{.spec.template.spec.containers[0].args}' | grep -q kubelet-insecure-tls || \
		kubectl patch deployment metrics-server -n kube-system --type='json' -p='[{"op":"add","path":"/spec/template/spec/containers[0]/args/-","value":"--kubelet-insecure-tls"}]'
	kubectl rollout status deployment/metrics-server -n kube-system --timeout=120s
	kubectl apply -f deploy/k8s/local-kind/00-namespace-config.yaml
	kubectl apply -f deploy/k8s/local-kind/01-redis.yaml -f deploy/k8s/local-kind/02-gateway.yaml -f deploy/k8s/local-kind/03-hpa.yaml -f deploy/k8s/local-kind/04-prometheus.yaml -f deploy/k8s/local-kind/05-mock-llm.yaml
	@for dep in redis mock-llm devdesk-gateway prometheus; do kubectl rollout status deployment/$$dep -n devdesk --timeout=120s; done

k8s-status: ## Show Pods, Services, HPA, and CPU/RAM usage in namespace devdesk
	kubectl get pods,svc,hpa -n devdesk
	@kubectl top pods -n devdesk || true

k8s-down: ## Delete local kind cluster to reclaim laptop RAM
	kind delete cluster --name $(KIND_CLUSTER)

load-test: ## Run async Gateway SLA load test (c=1,5,10,20) and record Table 3 + HPA timeline
	uv run python benchmarks/load_test_gateway.py --output docs/results/phase4_k8s_sla_report.json
