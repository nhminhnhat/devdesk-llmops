"""Offline CPU unit tests for `training/modal_runner.py` and `configs/training.yaml`."""

from dataclasses import asdict
from pathlib import Path

import pytest

from training.modal_runner import (
    SpendRecord,
    append_spend_ledger,
    check_budget_guard,
    estimate_run_cost_usd,
    load_total_spend_usd,
    load_training_config,
)
from training.train_peft import TrainConfig

A100_PROFILE = {
    "modal_gpu": "A100-40GB",
    "rate_per_hour_usd": 2.10,
    "smoke_estimated_sec": 180,
    "full_estimated_sec": 420,
}


def test_load_training_config_and_base_overlay_merge() -> None:
    """YAML separates Base from Overlay, merges cleanly, and logs overlay fields."""
    cfg = load_training_config()
    assert cfg["cloud"]["default_gpu"] == "a100"
    assert cfg["cloud"]["default_smoke_gpu"] == "a10g"
    assert isinstance(cfg["training"]["learning_rate"], float)
    assert "modes" not in cfg["training"]
    assert {"smoke", "full"} <= set(cfg["modes"])

    merged = {**cfg["training"], **cfg["modes"]["full"]}
    train_cfg = TrainConfig(skill="sql", mode="full", **merged)
    assert train_cfg.max_steps == -1
    assert train_cfg.num_train_epochs == 2.0
    assert asdict(train_cfg)["max_steps"] == -1
    assert asdict(train_cfg)["num_train_epochs"] == 2.0

    smoke_merged = {**cfg["training"], **cfg["modes"]["smoke"], "max_steps": 25}
    override_cfg = TrainConfig(skill="sql", mode="smoke", **smoke_merged)
    assert override_cfg.max_steps == 25


def test_estimate_run_cost_usd_handles_positive_zero_and_negative() -> None:
    """Wall-clock seconds convert accurately to USD and clamp negative durations."""
    assert estimate_run_cost_usd(180.0, 2.10) == 0.105
    assert estimate_run_cost_usd(0.0, 2.10) == 0.0
    assert estimate_run_cost_usd(-45.0, 2.10) == 0.0


def test_load_total_spend_usd_filters_by_since_utc(tmp_path: Path) -> None:
    """Billing cutoff filters older cycles while counting failed runs in current cycle."""
    ledger = tmp_path / "ledger.jsonl"
    append_spend_ledger(
        SpendRecord("2026-12-10T12:00:00Z", "sql", "full", "A100-40GB", 428.0, 0.25, "ok"),
        ledger,
    )
    append_spend_ledger(
        SpendRecord("2026-12-16T08:00:00Z", "sql", "smoke", "A100-40GB", 95.0, 0.0554, "failed"),
        ledger,
    )
    append_spend_ledger(
        SpendRecord("2026-12-16T09:00:00Z", "sql", "smoke", "A100-40GB", 180.0, 0.105, "ok"),
        ledger,
    )

    assert load_total_spend_usd(ledger) == 0.4104
    assert load_total_spend_usd(ledger, since_utc="2026-12-16T00:00:00Z") == 0.1604


def test_check_budget_guard_smoke_gate_and_skill_isolation(tmp_path: Path) -> None:
    """Full training requires a passing smoke run per skill unless explicitly overridden."""
    ledger = tmp_path / "ledger.jsonl"

    with pytest.raises(RuntimeError, match="run --mode smoke"):
        check_budget_guard("sql", "full", A100_PROFILE, ledger, budget_cap_usd=10.0)
    assert check_budget_guard("sql", "smoke", A100_PROFILE, ledger, budget_cap_usd=10.0) == (
        0.0,
        0.105,
    )

    append_spend_ledger(
        SpendRecord("2026-12-16T08:00:00Z", "sql", "smoke", "A100-40GB", 95.0, 0.0554, "failed"),
        ledger,
    )
    with pytest.raises(RuntimeError, match="run --mode smoke"):
        check_budget_guard("sql", "full", A100_PROFILE, ledger, budget_cap_usd=10.0)

    append_spend_ledger(
        SpendRecord("2026-12-16T08:10:00Z", "sql", "smoke", "A100-40GB", 165.0, 0.0963, "ok"),
        ledger,
    )
    assert check_budget_guard("sql", "full", A100_PROFILE, ledger, budget_cap_usd=10.0) == (
        0.1517,
        0.245,
    )

    with pytest.raises(RuntimeError, match="run --mode smoke"):
        check_budget_guard("python", "full", A100_PROFILE, ledger, budget_cap_usd=10.0)

    assert check_budget_guard(
        "python",
        "full",
        A100_PROFILE,
        ledger,
        budget_cap_usd=10.0,
        allow_full_without_smoke=True,
    ) == (0.1517, 0.245)


def test_check_budget_guard_blocks_when_over_budget_cap(tmp_path: Path) -> None:
    """Budget cap blocks runs even when smoke passed or allow_full_without_smoke is True."""
    ledger = tmp_path / "ledger.jsonl"
    append_spend_ledger(
        SpendRecord("2026-12-16T08:10:00Z", "sql", "smoke", "A100-40GB", 165.0, 9.85, "ok"),
        ledger,
    )

    with pytest.raises(RuntimeError, match="Budget cap exceeded"):
        check_budget_guard("sql", "full", A100_PROFILE, ledger, budget_cap_usd=10.0)

    with pytest.raises(RuntimeError, match="Budget cap exceeded"):
        check_budget_guard(
            "python",
            "full",
            A100_PROFILE,
            ledger,
            budget_cap_usd=10.0,
            allow_full_without_smoke=True,
        )


def test_load_training_config_falls_back_to_remote_project_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve configs/training.yaml under REMOTE_PROJECT_DIR when cwd lacks configs/."""
    import training.modal_runner as modal_runner

    repo_root = Path(__file__).resolve().parent.parent
    monkeypatch.setattr(modal_runner, "REMOTE_PROJECT_DIR", str(repo_root))
    monkeypatch.chdir(tmp_path)

    loaded = modal_runner.load_training_config()
    assert loaded["cloud"]["default_gpu"] == "a100"
