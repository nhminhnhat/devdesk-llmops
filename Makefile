.PHONY: help check types data preflight dry smoke full eval-smoke eval-full eval-watch eval-ps eval-logs eval-report mlflow
.DEFAULT_GOAL := help

SKILL ?= sql
MODE ?= smoke
GPU ?=
HF_REPO ?=
GPU_FLAG := $(if $(GPU),--gpu $(GPU),)
HF_REPO_FLAG := $(if $(HF_REPO),--hf-repo-id $(HF_REPO),)
REPO_ROOT := $(CURDIR)

help: ## Show available Phase 1 dev/debug targets
	@awk 'BEGIN {FS = ":.*## "; print "Usage: make <target> [SKILL=sql|python] [GPU=a100|a10g|t4] [HF_REPO=user/repo]\n"} /^[a-zA-Z_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

check: ## Run ruff lint, pytest, and CWD=/tmp auto-import gate ($0)
	@echo "[1/3] Ruff lint..."
	uv run ruff check backend/ training/ modal_serving/ tests/ scripts/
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
