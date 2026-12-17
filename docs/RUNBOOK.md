# DevDesk-AI — Runbook

> Command reference for reproducing each stage of `devdesk-llmops`. Sections are added incrementally as each phase is verified.

---

## Phase 1: Data Preparation, Offline Checks & Modal LoRA Training

### 1. Prerequisites & Secrets Setup

Install Python dependencies into `.venv`, install the Modal CLI tool (isolated from `.venv` with `python-dotenv` + `pyyaml`), and prepare your local `.env` (never commit `.env`):

```bash
uv sync
uv tool install --with python-dotenv --with pyyaml modal --force
cp .env.example .env
```

Authenticate your Modal account (or add a second profile) and create the `devdesk-secrets` secret from `.env` (once per Modal account; never paste real tokens into code or docs):

```bash
modal setup                       # First-time browser auth (primary profile)
modal token new --profile acc2    # Optional: add a second Modal account
modal profile list
modal profile current
# modal profile activate acc2     # Switch profile (update budget_since_utc in configs/training.yaml)

# Minimum required in .env: HF_TOKEN (Fine-grained Read public gated + Write personal namespace).
# MLFLOW_TRACKING_* is optional; metrics always persist to `metrics.json` in `devdesk-train-outputs`.
modal secret create devdesk-secrets --from-dotenv .env --force
modal secret list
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

#### Step 1 — Pre-flight Dry Run & CPU Container Check

Verify `configs/training.yaml`, Cost Guard gates, and remaining budget locally (`$0.00`), then validate real container `transformers`/`trl` `SFTConfig` compatibility on Modal CPU (`~$0.0003`):

```bash
modal run training/modal_runner.py --skill sql --mode smoke --dry-run
modal run training/modal_runner.py --skill sql --mode smoke --preflight
```

#### Step 2 — Sequential Smoke Runs (`A10G`, Warm Volume Cache + Unlock `full`)

Smoke runs default to `a10g` (`$1.10/h`, the cheapest Ampere GPU with native `BF16` parity with `A100`). Run `sql` alone first so the `7.51 GB` base model downloads once into `devdesk-hf-cache`, then run `python` smoke on the warm cache:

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

> Optional runner flags: `--preflight` (CPU-only container check), `--gpu a100|a10g|t4` (`smoke` defaults to `a10g`, `full` defaults to `a100`; use `--gpu t4` to test 4-bit QLoRA), `--budget-cap <usd>` (override YAML cap), and `--allow-full-without-smoke` (bypass Gate 1 on a fresh machine while keeping Gate 2 budget cap active). `training/train_peft.py` auto-detects `warmup_ratio` (Transformers v4, e.g., Kaggle) vs. `warmup_steps` (Transformers v5, e.g., Modal) via `SFTConfig.__dataclass_fields__`.

### 5. Inspect Spend Ledger & Modal Volume Artifacts (`$0.00`)

```bash
cat training/.spend-ledger.jsonl
modal volume ls devdesk-train-outputs

# Download saved metrics locally when needed
modal volume get devdesk-train-outputs sql-copilot-lora/metrics.json ./outputs/sql_metrics.json
modal volume get devdesk-train-outputs python-code-lora/metrics.json ./outputs/python_metrics.json
```

### 6. Modal CLI Quick Reference (`tldr` Cheatsheet)

| Category | Command | What it does |
|---|---|---|
| **Auth / Profiles** | `modal setup` / `modal token new --profile <name>` | Authenticate primary or additional Modal account |
| | `modal profile list` / `modal profile current` | List profiles and check active account |
| | `modal profile activate <name>` | Switch active Modal profile |
| **Secrets** | `modal secret create <name> --from-dotenv .env --force` | Push `.env` variables as a cloud Secret |
| | `modal secret list` | List stored Secret names on active profile |
| **Execution** | `modal run <file.py> --flag val` | Execute `@app.local_entrypoint` once, then stop container |
| | `modal deploy <file.py>` | Deploy persistent serverless endpoint (Phase 2) |
| | `modal shell` | Open interactive Debian shell inside a remote container |
| **Apps & Logs** | `modal app list` / `modal app logs <app_name>` | List apps and stream runtime logs |
| | `modal app stats <app_name>` / `modal app stop <app_id>` | Inspect app stats or terminate a running app |
| **Volumes** | `modal volume list` / `modal volume ls <vol>` | List Volumes or browse files inside a Volume |
| | `modal volume get <vol> <remote_path> <local_path>` | Download files/folders from Cloud Volume to laptop |
| | `modal volume put <vol> <local_path> <remote_path>` | Upload local files/folders to Cloud Volume |
| | `modal volume rm <vol> <remote_path>` | Delete a file or directory inside a Volume |

### 7. Optional Dev / Debug Helper (`Makefile`)

For rapid local iteration and pre-flight debugging without typing individual commands, `Makefile` chains `ruff`, `pytest`, `CWD=/tmp` auto-imports, and optional Modal CPU preflight (GPU defaults remain in `configs/training.yaml`):

| Command | What it runs | Cost |
|---|---|---|
| `make check` | Local `ruff` lint + `pytest` + `CWD=/tmp` auto-import check | `$0.00` |
| `make types` | Static type & signature check (`uvx pyright backend/ training/`) | `$0.00` |
| `make preflight [SKILL=sql] [MODE=smoke]` | Local gate + Modal CPU container check | `~$0.0003` |
| `make dry [SKILL=sql] [MODE=smoke] [GPU=...]` | Local gate + Modal Cost Guard `--dry-run` | `$0.00` |
| `make smoke [SKILL=sql] [GPU=...]` | Local gate + preflight + Modal smoke (YAML default: `a10g`) | `~$0.03` |
| `make full [SKILL=sql] [GPU=...]` | Local gate + preflight + Modal full (YAML default: `a100`) | `~$0.25` |
