.PHONY: help check types preflight dry smoke full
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
	uv run ruff check backend/ training/ tests/ scripts/
	@echo "[2/3] Pytest..."
	uv run pytest -q
	@echo "[3/3] CWD=/tmp auto-import check..."
	@(cd /tmp && PYTHONPATH="$(REPO_ROOT)" "$(REPO_ROOT)/.venv/bin/python" -c "import importlib; from pathlib import Path; repo = Path('$(REPO_ROOT)'); mods = sorted(p.relative_to(repo).with_suffix('').as_posix().replace('/', '.') for pkg in ('backend', 'training') for p in (repo / pkg).rglob('*.py') if p.name != '__init__.py' and '__pycache__' not in p.parts); [importlib.import_module(m) for m in mods]; print(f'CWD=/tmp import OK ({len(mods)} modules)')")

types: ## Run zero-test static type check with pyright ($0)
	uvx pyright backend/ training/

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
