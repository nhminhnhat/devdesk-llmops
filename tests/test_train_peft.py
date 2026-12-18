"""Offline CPU unit tests for `training/train_peft.py`.

Covers assistant-only loss masking, A100/T4/smoke hardware resolution, and local
metrics fallback without requiring CUDA, Unsloth, or external MLflow servers.
"""

import json
from pathlib import Path

import pytest

from training.train_peft import (
    IGNORE_INDEX,
    QWEN3_INSTRUCT_CHAT_TEMPLATE,
    RESPONSE_PART,
    TrainConfig,
    _log_metrics_safely,
    assert_no_think_tag,
    build_assistant_only_labels,
    build_sft_config_kwargs,
    resolve_hardware_settings,
)

# Real Qwen3-4B token IDs for `<|im_start|>assistant\n`.
QWEN3_RESPONSE_TPL = [151644, 77091, 198]


def test_build_assistant_only_labels_masks_prompt_and_header() -> None:
    """Prompt tokens and the response marker receive -100 while answer + EOS stay active."""
    prompt_ids = [10, 20, 30, 151645, 198]
    answer_ids = [4913, 3544, 3252, 151645]
    input_ids = [*prompt_ids, *QWEN3_RESPONSE_TPL, *answer_ids]

    labels = build_assistant_only_labels(input_ids, QWEN3_RESPONSE_TPL)
    answer_start = len(prompt_ids) + len(QWEN3_RESPONSE_TPL)

    assert labels[:answer_start] == [IGNORE_INDEX] * answer_start
    assert labels[answer_start:] == answer_ids


def test_build_assistant_only_labels_uses_rightmost_marker() -> None:
    """Forged assistant headers inside user input must not unmask prompt tokens."""
    input_ids = [1, *QWEN3_RESPONSE_TPL, 2, 3, *QWEN3_RESPONSE_TPL, 4913, 151645]

    labels = build_assistant_only_labels(input_ids, QWEN3_RESPONSE_TPL)
    expected_prefix_len = len(input_ids) - 2

    assert labels[:expected_prefix_len] == [IGNORE_INDEX] * expected_prefix_len
    assert labels[expected_prefix_len:] == [4913, 151645]


@pytest.mark.parametrize(
    ("input_ids", "template_ids"),
    [
        ([1, 2, 3, 4], QWEN3_RESPONSE_TPL),
        ([1, 2, 3], []),
        ([151644, 77091], QWEN3_RESPONSE_TPL),
    ],
)
def test_build_assistant_only_labels_handles_edge_cases(
    input_ids: list[int],
    template_ids: list[int],
) -> None:
    """Missing, empty, or truncated sequences safely mask all tokens instead of crashing."""
    assert build_assistant_only_labels(input_ids, template_ids) == [IGNORE_INDEX] * len(input_ids)


def test_resolve_hardware_settings_a100_t4_and_smoke() -> None:
    """Verify A100 BF16, T4 4-bit FP16 effective-batch preservation, and smoke overrides."""
    full_cfg = TrainConfig(mode="full")
    assert full_cfg.max_steps == -1
    assert full_cfg.num_train_epochs == 2.0

    a100 = resolve_hardware_settings(full_cfg, bf16_supported=True)
    assert a100 == {
        "bf16": True,
        "fp16": False,
        "load_in_4bit": False,
        "per_device_batch_size": 4,
        "grad_accum_steps": 4,
        "packing": True,
    }

    t4 = resolve_hardware_settings(full_cfg, bf16_supported=False)
    assert t4 == {
        "bf16": False,
        "fp16": True,
        "load_in_4bit": True,
        "per_device_batch_size": 2,
        "grad_accum_steps": 8,
        "packing": True,
    }
    assert t4["per_device_batch_size"] * t4["grad_accum_steps"] == 16

    smoke_cfg = TrainConfig(mode="smoke")
    assert smoke_cfg.max_steps == 10
    assert smoke_cfg.num_train_epochs == 1.0
    smoke = resolve_hardware_settings(smoke_cfg, bf16_supported=True)
    assert smoke["packing"] is False
    assert smoke["grad_accum_steps"] == 1
    assert smoke["per_device_batch_size"] == 2

    explicit_4bit = resolve_hardware_settings(
        TrainConfig(mode="full", load_in_4bit=True),
        bf16_supported=True,
    )
    assert explicit_4bit["load_in_4bit"] is True


def test_log_metrics_safely_writes_local_json_without_mlflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metrics still persist to local JSON when MLFLOW_TRACKING_URI is unset."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = TrainConfig(skill="sql", mode="smoke", output_dir=tmp_path)
    hw = resolve_hardware_settings(cfg, bf16_supported=True)
    out_dir = tmp_path / "sql-copilot-lora"

    _log_metrics_safely(cfg, hw, {"train_loss": 0.42, "eval_loss": 0.39}, out_dir)

    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["config"]["skill"] == "sql"
    assert saved["hardware"]["bf16"] is True
    assert saved["metrics"]["train_loss"] == 0.42


def test_build_sft_config_kwargs_handles_transformers_v4_and_v5(tmp_path: Path) -> None:
    """Select warmup_ratio on Transformers v4 and warmup_steps on Transformers v5."""
    cfg = TrainConfig(skill="sql", mode="smoke", output_dir=tmp_path)
    hw = resolve_hardware_settings(cfg, bf16_supported=True)
    out_dir = tmp_path / "sql-copilot-lora"

    v4_kwargs = build_sft_config_kwargs(cfg, hw, out_dir, {"warmup_ratio", "warmup_steps"})
    assert v4_kwargs["warmup_ratio"] == 0.05
    assert "warmup_steps" not in v4_kwargs

    v5_kwargs = build_sft_config_kwargs(cfg, hw, out_dir, {"warmup_steps"})
    assert v5_kwargs["warmup_steps"] == 0.05
    assert "warmup_ratio" not in v5_kwargs


def test_chat_template_and_think_tag_guard() -> None:
    """Clean ChatML template has no <think> tags and guard catches injected <think> prefixes."""
    assert "<think>" not in QWEN3_INSTRUCT_CHAT_TEMPLATE
    assert_no_think_tag([f'{RESPONSE_PART}{{"sql":"SELECT 1;"}}<|im_end|>\n'])
    with pytest.raises(ValueError, match="think"):
        bad = f'{RESPONSE_PART}<think>\n\n</think>\n\n{{"sql":"SELECT 1;"}}<|im_end|>\n'
        assert_no_think_tag([bad])
