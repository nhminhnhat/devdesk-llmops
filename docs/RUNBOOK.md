# DevDesk-AI — Runbook

> Command reference for reproducing each stage of `devdesk-llmops`. Sections are added incrementally as each phase is verified.

---

## Phase 1: Data Preparation, Offline Checks & Modal LoRA Training

### 1. Prerequisites & Secrets Setup

Install Python dependencies into `.venv` and prepare your local `.env` (never commit `.env`):

```bash
uv sync
cp .env.example .env
```

Verify the Modal CLI profile and create the `devdesk-secrets` secret (once per Modal account; use your real tokens locally, never paste them into code or docs):

```bash
modal profile current
modal secret list

modal secret create devdesk-secrets \
  HF_TOKEN="<hf_token>" \
  MLFLOW_TRACKING_URI="https://dagshub.com/<dagshub_user>/devdesk-llmops.mlflow" \
  MLFLOW_TRACKING_USERNAME="<dagshub_user>" \
  MLFLOW_TRACKING_PASSWORD="<dagshub_token>"
```

### 2. Offline Verification (Laptop CPU, `$0.00`)

```bash
uv run ruff check .
uv run pytest -v
```

### 3. Dataset Preparation (`smoke` vs. `full`)

Run from the repository root using `-m` so Python resolves `backend.models.contracts`:

```bash
# Smoke subset: 50 train / 10 val / 20 test per skill
uv run python -m training.prepare_data --mode smoke

# Full subset: 3500 train / 200 val / 300 test per skill
uv run python -m training.prepare_data --mode full

wc -l data/processed/sql/*.jsonl data/processed/python/*.jsonl
```

### 4. Cloud LoRA Training on Modal (Cost-Guarded)

#### Step 1 — Pre-flight Dry Run (`$0.00`)

Verify `configs/training.yaml`, Cost Guard gates, and remaining budget without starting a GPU container:

```bash
modal run training/modal_runner.py --skill sql --mode smoke --dry-run
```

#### Step 2 — Sequential Smoke Runs (Warm Volume Cache + Unlock `full`)

Run `sql` alone first so the `7.51 GB` base model downloads once into `devdesk-hf-cache`, then run `python` smoke on the warm cache:

```bash
modal run training/modal_runner.py --skill sql --mode smoke
modal run training/modal_runner.py --skill python --mode smoke
```

#### Step 3 — Parallel Full Training (`sql` & `python`)

Ensure `data/processed/` contains the `full` dataset (`3500` train rows per skill) and run pre-flight `--dry-run` checks first:

```bash
modal run training/modal_runner.py --skill sql --mode full --dry-run
modal run training/modal_runner.py --skill python --mode full --dry-run
```

Launch both adapters in two separate terminals:

```bash
# Terminal 1
modal run training/modal_runner.py \
  --skill sql --mode full \
  --hf-repo-id <hf_user>/devdesk-sql-copilot-lora

# Terminal 2
modal run training/modal_runner.py \
  --skill python --mode full \
  --hf-repo-id <hf_user>/devdesk-python-code-lora
```

> Optional GPU override: pass `--gpu a10g` or `--gpu t4` (defaults to `a100` in `configs/training.yaml`).

### 5. Inspect Spend Ledger & Modal Volume Artifacts (`$0.00`)

```bash
cat training/.spend-ledger.jsonl
modal volume ls devdesk-train-outputs

# Download saved metrics locally when needed
modal volume get devdesk-train-outputs sql-copilot-lora/metrics.json ./outputs/sql_metrics.json
modal volume get devdesk-train-outputs python-code-lora/metrics.json ./outputs/python_metrics.json
```
