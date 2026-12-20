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
CONCURRENCIES ?= 1,5,10,20
LOAD_SEC ?=
LOAD_OUT ?= benchmarks/results/k8s_sla_report.json
export PATH := $(HOME)/.local/bin:$(PATH)
GPU_FLAG := $(if $(GPU),--gpu $(GPU),)
HF_REPO_FLAG := $(if $(HF_REPO),--hf-repo-id $(HF_REPO),)
LOAD_SEC_FLAGS := $(if $(LOAD_SEC),--duration-sec $(LOAD_SEC) --peak-duration-sec $(LOAD_SEC),)
REPO_ROOT := $(CURDIR)

help: ## Show this help message
	@awk 'BEGIN { \
		FS = ":.*## "; \
		print "DevDesk-AI commands"; \
		print "Start here:"; \
		print "  make check           Run lint, unit tests, and import checks"; \
		print "  make serve-gateway   Run FastAPI gateway locally (http://127.0.0.1:8080)"; \
		print "  make serve-ui        Run Gradio demo UI (http://127.0.0.1:7860)"; \
	} \
	/^##@/ { printf "\n%s\n", substr($$0, 5); next } \
	/^[a-zA-Z0-9_-]+:.*## / && $$1 != "help" { printf "  %-16s %s\n", $$1, $$2 } \
	END { \
		print "\nCommon overrides:"; \
		print "  SKILL=sql|python  MODE=smoke|full  GPU=a100|a10g|t4"; \
		print "  VLLM_GPU=a10g|t4|a100  VLLM_URL=https://...  SCENARIO=prefix|sweep  PREFIX_CACHING=1|0"; \
		print "  HF_REPO=user/repo  IMAGE_TAG=devdesk-gateway:local  KIND_CLUSTER=devdesk"; \
		print "  CONCURRENCIES=1,5,10,20  LOAD_SEC=30  LOAD_OUT=benchmarks/results/k8s_sla_report.json"; \
	}' $(MAKEFILE_LIST)

##@ Quick start (local laptop, $0)

check: ## Run ruff lint, pytest, and CWD=/tmp auto-import gate ($0)
	@echo "[1/3] Ruff lint..."
	uv run ruff check backend/ frontend/ training/ modal_serving/ benchmarks/ tests/ scripts/
	@echo "[2/3] Pytest..."
	uv run pytest -q
	@echo "[3/3] CWD=/tmp auto-import check..."
	@(cd /tmp && PYTHONPATH="$(REPO_ROOT)" "$(REPO_ROOT)/.venv/bin/python" -c "import importlib; from pathlib import Path; repo = Path('$(REPO_ROOT)'); mods = sorted(p.relative_to(repo).with_suffix('').as_posix().replace('/', '.') for pkg in ('backend', 'training', 'modal_serving') for p in (repo / pkg).rglob('*.py') if p.name != '__init__.py' and '__pycache__' not in p.parts); [importlib.import_module(m) for m in mods]; print(f'CWD=/tmp import OK ({len(mods)} modules)')")

types: ## Run zero-test static type check with pyright ($0)
	uvx pyright backend/ training/

serve-gateway: ## Run local async FastAPI Gateway on http://127.0.0.1:8080
	uv run uvicorn backend.main:app --host 0.0.0.0 --port 8080 --reload

serve-ui: ## Launch minimal Gradio demo UI on http://127.0.0.1:7860
	uv run --group ui python frontend/app.py

##@ Docker & local Kubernetes (kind)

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
		kubectl patch deployment metrics-server -n kube-system --type='json' -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
	kubectl rollout status deployment/metrics-server -n kube-system --timeout=120s
	kubectl apply -f deploy/k8s/local-kind/00-namespace-config.yaml
	kubectl apply -f deploy/k8s/local-kind/01-redis.yaml -f deploy/k8s/local-kind/02-gateway.yaml -f deploy/k8s/local-kind/03-hpa.yaml -f deploy/k8s/local-kind/04-prometheus.yaml -f deploy/k8s/local-kind/05-mock-llm.yaml
	@for dep in redis mock-llm devdesk-gateway prometheus; do kubectl rollout status deployment/$$dep -n devdesk --timeout=120s; done

k8s-status: ## Show Pods, Services, HPA, and CPU/RAM usage in namespace devdesk
	kubectl get pods,svc,hpa -n devdesk
	@kubectl top pods -n devdesk || true

load-test: ## Run async Gateway SLA load test (CONCURRENCIES=1,5,10,20, LOAD_SEC=30, LOAD_OUT=...)
	uv run python benchmarks/load_test_gateway.py --concurrencies $(CONCURRENCIES) $(LOAD_SEC_FLAGS) --output $(LOAD_OUT)

k8s-down: ## Delete local kind cluster to reclaim laptop RAM
	kind delete cluster --name $(KIND_CLUSTER)

##@ Data & LoRA training (Modal GPU)

data: ## Build processed train/val/test datasets (MODE=smoke|full, $0)
	uv run python -m training.prepare_data --mode $(MODE)

dry: check ## Run local gate + Modal Cost Guard dry-run ($0)
	modal run training/modal_runner.py --skill $(SKILL) --mode $(MODE) $(GPU_FLAG) --dry-run

preflight: check ## Run local gate + Modal CPU container check (~$0.0003)
	modal run training/modal_runner.py --skill $(SKILL) --mode $(MODE) --preflight

smoke: check ## Run local gate + preflight + Modal smoke (YAML default: a10g)
	modal run training/modal_runner.py --skill $(SKILL) --mode smoke --preflight
	modal run training/modal_runner.py --skill $(SKILL) --mode smoke $(GPU_FLAG)

full: check ## Run local gate + preflight + Modal full (YAML default: a100)
	modal run training/modal_runner.py --skill $(SKILL) --mode full --preflight
	modal run training/modal_runner.py --skill $(SKILL) --mode full $(GPU_FLAG) $(HF_REPO_FLAG)

##@ Offline evaluation & MLflow (Kaggle 2x T4)

eval-smoke: check ## Run local gate + Kaggle 2x T4 10-sample LoRA smoke
	uv run python scripts/kaggle_eval.py push --limit 10 --pairs lora --wait

eval-full: check ## Run local gate + Kaggle 2x T4 full 300-sample eval
	uv run python scripts/kaggle_eval.py push --wait

eval-watch: ## Watch active Kaggle kernel with live spinner and auto-pull on completion
	uv run python scripts/kaggle_eval.py watch

eval-ps: ## Show Kaggle kernel status, recent runs, and weekly GPU quota
	uv run python scripts/kaggle_eval.py ps

eval-logs: ## Print clean stderr traceback lines from Kaggle kernel logs via jq
	uv run python scripts/kaggle_eval.py logs | jq -r '.[] | select(.stream_name=="stderr") | .data'

eval-report: ## Recompute eval JSON report + Python forensics and log to MLflow ($0)
	uv run python scripts/report_eval.py --export-json docs/results/phase1_eval_report.json --log-mlflow

mlflow: ## Launch Local MLflow UI on http://127.0.0.1:5000 ($0)
	uv run mlflow ui

##@ GPU serving & benchmarks (Modal vLLM)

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
