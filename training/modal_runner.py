"""Config-driven Modal GPU training runner with Cost Guard and spend ledger.

Sections:
    1. Config & Spend Ledger: YAML loader, SpendRecord, and append-only JSONL I/O.
    2. Pre-flight Cost Guard: smoke-before-full gate and cumulative budget cap check.
    3. Remote GPU Worker: Modal Image, persistent Volumes, Secrets, and `train_remote()`.
    4. Local CLI Entrypoint: input checks, `--dry-run`, GPU dispatch, and `finally` ledger.
"""

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

try:
    import modal
except ModuleNotFoundError:
    modal = None  # Allow offline CPU pytest without installing Modal in .venv.

APP_NAME = "devdesk-train-runner"
DEFAULT_CONFIG_PATH = Path("configs/training.yaml")
HF_CACHE_DIR = "/root/.cache/huggingface"
OUTPUTS_DIR = "/outputs"
REMOTE_PROJECT_DIR = "/root/project"


# 1. Configuration loader and append-only spend ledger (offline CPU-safe)


def load_training_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load training and cloud GPU profile settings from YAML (local or Modal container)."""
    if config_path is None:
        # Modal Pass-2 imports this file from `/root`, where configs live under `/root/project`.
        candidates = (
            DEFAULT_CONFIG_PATH,
            Path(f"{REMOTE_PROJECT_DIR}/configs/training.yaml"),
        )
        config_path = next((path for path in candidates if path.exists()), DEFAULT_CONFIG_PATH)
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class SpendRecord:
    """Single GPU run cost record persisted to the local JSONL spend ledger."""

    timestamp_utc: str
    skill: str
    mode: str
    gpu: str
    duration_sec: float
    cost_usd: float
    status: str


def _read_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entries.append(json.loads(line))
    return entries


def estimate_run_cost_usd(duration_sec: float, rate_per_hour: float) -> float:
    """Convert GPU wall-clock seconds into estimated USD cost."""
    return round(max(0.0, duration_sec) * (rate_per_hour / 3600.0), 4)


def load_total_spend_usd(ledger_path: Path, since_utc: str | None = None) -> float:
    """Sum cumulative USD spend in the JSONL ledger, optionally filtering from `since_utc`."""
    # Filter by cutoff_time so a new credit cycle resets budget tracking without deleting history.
    cutoff_time = datetime.fromisoformat(since_utc) if since_utc else None
    total_usd = 0.0
    for entry in _read_ledger(ledger_path):
        if cutoff_time and datetime.fromisoformat(entry["timestamp_utc"]) < cutoff_time:
            continue
        total_usd += float(entry["cost_usd"])
    return round(total_usd, 4)


def append_spend_ledger(record: SpendRecord, ledger_path: Path) -> None:
    """Append one run record to the JSONL spend ledger."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_path.open("a", encoding="utf-8") as ledger_file:
        ledger_file.write(json.dumps(asdict(record)) + "\n")


# 2. Pre-flight Cost Guard (smoke-before-full gate and cumulative budget cap)


def _has_passed_smoke(ledger_path: Path, skill: str) -> bool:
    """Return True if `skill` already has a successful smoke run in the ledger."""
    return any(
        entry.get("skill") == skill
        and entry.get("mode") == "smoke"
        and entry.get("status") == "ok"
        for entry in _read_ledger(ledger_path)
    )


def check_budget_guard(
    skill: str,
    mode: str,
    gpu_profile: dict[str, Any],
    ledger_path: Path,
    budget_cap_usd: float,
    since_utc: str | None = None,
    allow_full_without_smoke: bool = False,
) -> tuple[float, float]:
    """Enforce smoke-before-full and cumulative budget cap; return `(spent, estimated)`."""
    # Fail fast locally before spinning up a billed GPU container if smoke has not passed yet.
    if mode == "full" and not allow_full_without_smoke:
        if not _has_passed_smoke(ledger_path, skill):
            raise RuntimeError(f"Blocked {skill}/full: run --mode smoke successfully first.")

    estimate_key = "smoke_estimated_sec" if mode == "smoke" else "full_estimated_sec"
    estimated_usd = estimate_run_cost_usd(
        duration_sec=float(gpu_profile[estimate_key]),
        rate_per_hour=float(gpu_profile["rate_per_hour_usd"]),
    )
    spent_usd = load_total_spend_usd(ledger_path, since_utc=since_utc)
    if spent_usd + estimated_usd > budget_cap_usd:
        raise RuntimeError(
            f"Budget cap exceeded: spent=${spent_usd:.4f} + "
            f"est=${estimated_usd:.4f} > cap=${budget_cap_usd:.2f}"
        )
    return spent_usd, estimated_usd


if modal is not None:

    # 3. Modal container image, persistent volumes, and remote GPU worker
    _CLOUD_CONFIG = load_training_config()["cloud"]
    app = modal.App(APP_NAME)
    hf_cache_vol = modal.Volume.from_name(
        _CLOUD_CONFIG["volumes"]["hf_cache"], create_if_missing=True
    )
    outputs_vol = modal.Volume.from_name(
        _CLOUD_CONFIG["volumes"]["outputs"], create_if_missing=True
    )
    train_image = (
        modal.Image
            .debian_slim(python_version="3.12")
            .pip_install("unsloth", "mlflow-skinny", "hf_transfer", "pyyaml")
            .env({"HF_HOME": HF_CACHE_DIR, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
            .add_local_dir("training", remote_path=f"{REMOTE_PROJECT_DIR}/training")
            .add_local_dir("configs", remote_path=f"{REMOTE_PROJECT_DIR}/configs")
            .add_local_dir("data/processed", remote_path=f"{REMOTE_PROJECT_DIR}/data/processed")
    )

    def _build_remote_peft_config(
        skill: str,
        mode: str,
        hf_repo_id: str | None = None,
    ) -> Any:
        """Merge Base + Overlay YAML into a remote `TrainConfig` inside the container."""
        if REMOTE_PROJECT_DIR not in sys.path:
            sys.path.insert(0, REMOTE_PROJECT_DIR)
        from training.train_peft import TrainConfig

        config = load_training_config(Path(f"{REMOTE_PROJECT_DIR}/configs/training.yaml"))
        model_cfg = config["model"]
        lora_cfg = config["lora"]
        # Merge static base hyperparameters with the active mode overlay (smoke vs. full).
        training_kwargs = {**config["training"], **config["modes"][mode]}
        return TrainConfig(
            skill=skill,
            mode=mode,
            model_id=model_cfg["base_model_id"],
            hf_repo_id=hf_repo_id,
            data_dir=Path(f"{REMOTE_PROJECT_DIR}/data/processed"),
            output_dir=Path(OUTPUTS_DIR),
            max_seq_len=model_cfg["max_seq_len"],
            lora_r=lora_cfg["r"],
            lora_alpha=lora_cfg["alpha"],
            lora_dropout=lora_cfg["dropout"],
            **training_kwargs,
        )

    @app.function(image=train_image, gpu=None, timeout=120)
    def preflight_remote(skill: str, mode: str) -> dict[str, Any]:
        """Validate YAML, data paths, and SFTConfig on CPU inside the Modal image."""
        peft_config = _build_remote_peft_config(skill, mode)
        import transformers
        import trl
        from trl import SFTConfig

        from training.train_peft import (
            TRAIN_DATA_FILES,
            build_sft_config_kwargs,
            resolve_hardware_settings,
        )

        train_rel, val_rel = TRAIN_DATA_FILES[skill]
        train_path = peft_config.data_dir / train_rel
        val_path = peft_config.data_dir / val_rel
        if not train_path.exists() or not val_path.exists():
            raise FileNotFoundError(f"Missing processed dataset files: {train_path}, {val_path}")

        warmup_key = "unknown"
        for bf16_supported in (True, False):
            hw = resolve_hardware_settings(peft_config, bf16_supported=bf16_supported)
            kwargs = build_sft_config_kwargs(
                peft_config,
                hw,
                peft_config.output_dir / f"{skill}-copilot-lora",
                SFTConfig.__dataclass_fields__,
            )
            warmup_key = "warmup_ratio" if "warmup_ratio" in kwargs else "warmup_steps"
            # Validate all SFTConfig keys without fp16/bf16 on a GPU-less preflight container.
            SFTConfig(**{**kwargs, "bf16": False, "fp16": False})

        return {
            "status": "ok",
            "skill": skill,
            "mode": mode,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "train_lines": len(train_path.read_text(encoding="utf-8").splitlines()),
            "val_lines": len(val_path.read_text(encoding="utf-8").splitlines()),
            "warmup_key": warmup_key,
        }

    @app.function(
        image=train_image,
        gpu=_CLOUD_CONFIG["gpu_profiles"][_CLOUD_CONFIG["default_gpu"]]["modal_gpu"],
        timeout=int(_CLOUD_CONFIG["timeout_sec"]),
        volumes={HF_CACHE_DIR: hf_cache_vol, OUTPUTS_DIR: outputs_vol},
        secrets=[modal.Secret.from_name(_CLOUD_CONFIG["modal_secret_name"])],
    )
    def train_remote(skill: str, mode: str, hf_repo_id: str | None = None) -> dict[str, Any]:
        """Execute LoRA SFT inside the remote Modal GPU container."""
        peft_config = _build_remote_peft_config(skill, mode, hf_repo_id=hf_repo_id)
        from training.train_peft import run_training

        start_time = time.monotonic()
        metrics = run_training(peft_config)
        # Modal Volumes buffer writes locally until commit() persists weights and adapters.
        hf_cache_vol.commit()
        outputs_vol.commit()
        return {"metrics": metrics, "elapsed_sec": round(time.monotonic() - start_time, 2)}

    # 4. Local CLI entrypoint, dynamic GPU dispatch, and crash-safe accounting
    @app.local_entrypoint()
    def main(
        skill: str = "sql",
        mode: str = "smoke",
        gpu: str | None = None,
        budget_cap: float | None = None,
        hf_repo_id: str | None = None,
        dry_run: bool = False,
        preflight: bool = False,
        allow_full_without_smoke: bool = False,
    ) -> None:
        """Run Cost Guard, dispatch Modal GPU training, and log actual spend."""
        # Validate CLI inputs and resolve active GPU profile
        config = load_training_config()
        cloud_cfg = config["cloud"]
        default_gpu = (
            cloud_cfg.get("default_smoke_gpu", cloud_cfg["default_gpu"])
            if mode == "smoke"
            else cloud_cfg["default_gpu"]
        )
        gpu_key = gpu or default_gpu
        gpu_profile = cloud_cfg["gpu_profiles"].get(gpu_key)

        if skill not in config["skills"] or mode not in {"smoke", "full"}:
            raise ValueError(f"Invalid skill={skill!r} or mode={mode!r}")
        if preflight:
            print(f"[Preflight] Checking Modal container & SFTConfig for {skill}/{mode}...")
            print(f"Preflight completed: {preflight_remote.remote(skill, mode)}")
            return
        if not gpu_profile or not gpu_profile.get("modal_gpu"):
            raise ValueError(f"Unsupported Modal GPU profile: {gpu_key!r}")

        # Run pre-flight Cost Guard before launching any billed GPU container
        effective_budget_cap = float(
            budget_cap if budget_cap is not None else cloud_cfg["budget_cap_usd"]
        )
        ledger_path = Path(cloud_cfg["ledger_path"])
        since_utc = cloud_cfg.get("budget_since_utc")

        spent_usd, estimated_usd = check_budget_guard(
            skill=skill,
            mode=mode,
            gpu_profile=gpu_profile,
            ledger_path=ledger_path,
            budget_cap_usd=effective_budget_cap,
            since_utc=since_utc,
            allow_full_without_smoke=allow_full_without_smoke,
        )
        remaining_usd = max(0.0, effective_budget_cap - spent_usd)
        print(f"[Guard] {skill}/{mode} gpu={gpu_profile['modal_gpu']} since={since_utc}")
        print(
            f"[Guard] cap=${effective_budget_cap:.2f} spent=${spent_usd:.4f} "
            f"est=${estimated_usd:.4f} remaining=${remaining_usd:.4f}"
        )
        if dry_run:
            return

        # Dispatch remote GPU job and record actual spend even on crash
        wall_start_time = time.monotonic()
        run_status = "ok"
        try:
            # Override the decorator GPU at call time so one image serves A100, A10G, or T4.
            remote_job = train_remote.with_options(gpu=gpu_profile["modal_gpu"])
            print(f"Training completed: {remote_job.remote(skill, mode, hf_repo_id)}")
        except Exception:
            run_status = "failed"
            raise
        finally:
            # Always record actual wall time even on failure so crashed runs never hide spend.
            elapsed_sec = round(time.monotonic() - wall_start_time, 2)
            actual_cost_usd = estimate_run_cost_usd(
                elapsed_sec, float(gpu_profile["rate_per_hour_usd"])
            )
            spend_record = SpendRecord(
                timestamp_utc=datetime.now(UTC).isoformat(),
                skill=skill,
                mode=mode,
                gpu=gpu_profile["modal_gpu"],
                duration_sec=elapsed_sec,
                cost_usd=actual_cost_usd,
                status=run_status,
            )
            append_spend_ledger(spend_record, ledger_path=ledger_path)
