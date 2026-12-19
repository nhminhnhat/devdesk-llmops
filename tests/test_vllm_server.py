"""Offline CPU unit tests for `modal_serving/vllm_server.py`."""

import pytest

from modal_serving.vllm_server import (
    BASE_MODEL_ID,
    GPU_PROFILES,
    LORA_MODULES,
    SERVED_MODEL_NAME,
    build_vllm_command,
    calc_cost_per_1m_tokens,
)


def _flag_value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_gpu_profiles_cover_table2_hardware_and_pricing() -> None:
    """Profiles define Table 2 GPU targets, hourly rates, and precision flags."""
    assert set(GPU_PROFILES) == {"t4", "a10g", "a100"}

    assert GPU_PROFILES["t4"].modal_gpu == "T4"
    assert GPU_PROFILES["t4"].rate_per_hour_usd == 0.59
    assert GPU_PROFILES["t4"].dtype == "float16"
    assert GPU_PROFILES["t4"].quantization == "bitsandbytes"
    assert GPU_PROFILES["t4"].enforce_eager is True

    assert GPU_PROFILES["a10g"].modal_gpu == "A10G"
    assert GPU_PROFILES["a10g"].rate_per_hour_usd == 1.10
    assert GPU_PROFILES["a10g"].dtype == "bfloat16"
    assert GPU_PROFILES["a10g"].quantization is None
    assert GPU_PROFILES["a10g"].enforce_eager is False

    assert GPU_PROFILES["a100"].modal_gpu == "A100-40GB"
    assert GPU_PROFILES["a100"].rate_per_hour_usd == 2.10
    assert GPU_PROFILES["a100"].dtype == "bfloat16"
    assert GPU_PROFILES["a100"].quantization is None
    assert GPU_PROFILES["a100"].enforce_eager is False


def test_build_vllm_command_t4_quantized_and_eager() -> None:
    """T4 enables bitsandbytes 4-bit quantization, eager mode, and case-insensitive lookup."""
    cmd = build_vllm_command("T4")
    assert cmd[:3] == ["vllm", "serve", BASE_MODEL_ID]
    assert _flag_value(cmd, "--served-model-name") == SERVED_MODEL_NAME
    assert _flag_value(cmd, "--dtype") == "float16"
    assert _flag_value(cmd, "--max-model-len") == "2048"
    assert _flag_value(cmd, "--quantization") == "bitsandbytes"
    assert _flag_value(cmd, "--load-format") == "bitsandbytes"

    for flag in (
        "--enforce-eager",
        "--enable-lora",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--lora-modules",
    ):
        assert flag in cmd

    for name, repo in LORA_MODULES.items():
        assert f"{name}={repo}" in cmd


def test_build_vllm_command_a10g_prefix_caching_on_and_off() -> None:
    """A10G runs unquantized bfloat16 and toggles prefix caching flags explicitly."""
    cmd_on = build_vllm_command("a10g", enable_prefix_caching=True)
    cmd_off = build_vllm_command("a10g", enable_prefix_caching=False)

    for cmd in (cmd_on, cmd_off):
        assert _flag_value(cmd, "--dtype") == "bfloat16"
        assert _flag_value(cmd, "--max-model-len") == "4096"
        for forbidden in ("--quantization", "--load-format", "--enforce-eager"):
            assert forbidden not in cmd

    assert "--enable-prefix-caching" in cmd_on
    assert "--no-enable-prefix-caching" not in cmd_on
    assert "--no-enable-prefix-caching" in cmd_off
    assert "--enable-prefix-caching" not in cmd_off


def test_build_vllm_command_a100_and_base_only_mode() -> None:
    """A100 supports both preloaded LoRAs and base-only startup with runtime hot-load."""
    cmd_full = build_vllm_command("a100")
    assert _flag_value(cmd_full, "--dtype") == "bfloat16"
    assert _flag_value(cmd_full, "--max-model-len") == "4096"
    assert "--enable-prefix-caching" in cmd_full
    assert "--lora-modules" in cmd_full
    assert "--quantization" not in cmd_full
    assert "--enforce-eager" not in cmd_full

    cmd_base = build_vllm_command("a100", load_lora_modules=False)
    assert "--enable-lora" in cmd_base
    assert "--lora-modules" not in cmd_base


def test_build_vllm_command_rejects_unknown_gpu_profile() -> None:
    """Unsupported GPU keys fail fast with a clear ValueError."""
    for bad_profile in ("l4", "h100"):
        with pytest.raises(ValueError, match="Unknown GPU profile"):
            build_vllm_command(bad_profile)


def test_calc_cost_per_1m_tokens_and_invalid_throughput() -> None:
    """Cost formula computes USD/1M output tokens and rejects non-positive throughput."""
    assert calc_cost_per_1m_tokens(0.59, 50.0) == 3.2778
    assert calc_cost_per_1m_tokens(1.10, 100.0) == 3.0556
    assert calc_cost_per_1m_tokens(2.10, 250.0) == 2.3333

    for bad_tps in (0.0, -12.5):
        with pytest.raises(ValueError, match="output_tokens_per_sec must be > 0"):
            calc_cost_per_1m_tokens(1.10, bad_tps)
