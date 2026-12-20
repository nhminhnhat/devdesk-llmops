"""Modal serverless vLLM engine with Multi-LoRA and dynamic GPU profiles."""

import os
import subprocess
from dataclasses import dataclass

try:
    import modal
except ModuleNotFoundError:
    modal = None  # Allow offline CPU checks/tests without Modal installed in .venv.

APP_NAME = "devdesk-vllm-server"
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
SERVED_MODEL_NAME = "qwen3-4b-base"
HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"
VLLM_PORT = 8000

LORA_MODULES: dict[str, str] = {
    "sql-copilot-lora": "Nhat42/devdesk-sql-copilot-lora",
    "python-code-lora": "Nhat42/devdesk-python-code-lora",
}


@dataclass(frozen=True)
class GPUProfile:
    """Per-GPU serving flags and hourly pricing for serving efficiency benchmarks."""

    name: str
    modal_gpu: str
    rate_per_hour_usd: float
    dtype: str
    quantization: str | None
    max_model_len: int
    gpu_memory_utilization: float
    enforce_eager: bool


GPU_PROFILES: dict[str, GPUProfile] = {
    "t4": GPUProfile("t4", "T4", 0.59, "float16", "bitsandbytes", 2048, 0.90, True),
    "a10g": GPUProfile("a10g", "A10G", 1.10, "bfloat16", None, 4096, 0.90, False),
    "a100": GPUProfile("a100", "A100-40GB", 2.10, "bfloat16", None, 4096, 0.90, False),
}


def calc_cost_per_1m_tokens(rate_per_hour_usd: float, output_tokens_per_sec: float) -> float:
    """Compute USD cost per 1M generated tokens from GPU hourly rate and throughput."""
    if output_tokens_per_sec <= 0:
        raise ValueError(f"output_tokens_per_sec must be > 0, got {output_tokens_per_sec}")
    return round((rate_per_hour_usd / (3600.0 * output_tokens_per_sec)) * 1_000_000, 4)


def build_vllm_command(
    gpu_profile: str = "a10g",
    *,
    enable_prefix_caching: bool = True,
    load_lora_modules: bool = True,
) -> list[str]:
    """Assemble the `vllm serve` CLI command for the requested GPU profile."""
    key = gpu_profile.lower()
    if key not in GPU_PROFILES:
        valid = ", ".join(sorted(GPU_PROFILES))
        raise ValueError(f"Unknown GPU profile '{gpu_profile}'. Valid profiles: {valid}")
    profile = GPU_PROFILES[key]

    cmd = [
        "vllm", "serve", BASE_MODEL_ID,
        "--host", "0.0.0.0", "--port", str(VLLM_PORT),
        "--served-model-name", SERVED_MODEL_NAME,
        "--dtype", profile.dtype,
        "--max-model-len", str(profile.max_model_len),
        "--gpu-memory-utilization", str(profile.gpu_memory_utilization),
        "--enable-lora", "--max-loras", "4", "--max-lora-rank", "16",
        "--enable-chunked-prefill",
    ]
    if load_lora_modules:
        modules = [f"{name}={repo}" for name, repo in LORA_MODULES.items()]
        cmd.extend(["--lora-modules", *modules])

    if profile.quantization:
        q = profile.quantization
        cmd.extend(["--quantization", q, "--load-format", q])
    if profile.enforce_eager:
        cmd.append("--enforce-eager")
    if enable_prefix_caching:
        cmd.append("--enable-prefix-caching")
    else:
        cmd.append("--no-enable-prefix-caching")

    return cmd


if modal is not None:
    ACTIVE_GPU_KEY = os.environ.get("DEVDESK_VLLM_GPU", "a10g").lower()
    if ACTIVE_GPU_KEY not in GPU_PROFILES:
        valid = ", ".join(sorted(GPU_PROFILES))
        raise ValueError(f"Invalid DEVDESK_VLLM_GPU='{ACTIVE_GPU_KEY}'. Choose from: {valid}")
    ACTIVE_PREFIX_CACHING = os.environ.get("DEVDESK_PREFIX_CACHING", "1") != "0"
    ACTIVE_SCALEDOWN_SEC = int(os.environ.get("DEVDESK_SCALEDOWN_SEC", "60"))

    app = modal.App(APP_NAME)
    hf_cache_vol = modal.Volume.from_name("devdesk-hf-cache", create_if_missing=True)
    vllm_cache_vol = modal.Volume.from_name("devdesk-vllm-cache", create_if_missing=True)

    # Set .entrypoint([]) so Modal's Python runner is not shadowed by the CUDA base image.
    vllm_image = (
        modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
        .entrypoint([])
        .pip_install(
            "vllm>=0.8.5,<0.12",
            "bitsandbytes>=0.45.3",
            "huggingface-hub[hf_transfer]>=0.30.0",
        )
        .env(
            {
                "HF_HOME": HF_CACHE_DIR,
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
            }
        )
    )

    @app.function(
        image=vllm_image,
        gpu=GPU_PROFILES[ACTIVE_GPU_KEY].modal_gpu,
        env={
            "DEVDESK_VLLM_GPU": ACTIVE_GPU_KEY,
            "DEVDESK_PREFIX_CACHING": "1" if ACTIVE_PREFIX_CACHING else "0",
        },
        scaledown_window=ACTIVE_SCALEDOWN_SEC,
        timeout=1800,
        secrets=[modal.Secret.from_name("devdesk-secrets")],
        volumes={HF_CACHE_DIR: hf_cache_vol, VLLM_CACHE_DIR: vllm_cache_vol},
    )
    @modal.concurrent(max_inputs=64)
    @modal.web_server(port=VLLM_PORT, startup_timeout=600)
    def serve() -> None:
        cmd = build_vllm_command(ACTIVE_GPU_KEY, enable_prefix_caching=ACTIVE_PREFIX_CACHING)
        print(f"Starting vLLM ({ACTIVE_GPU_KEY}): {' '.join(cmd)}")
        subprocess.Popen(cmd)
