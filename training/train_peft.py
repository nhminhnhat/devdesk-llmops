"""Fine-tune LoRA adapters on Qwen3-4B-Instruct-2507 with Unsloth, packing, and loss masking.

Inputs & Dependencies:
    - Processed JSONL chat datasets under `data/processed/{sql,python}/`.
    - Base model config & tokenizer (`Qwen/Qwen3-4B-Instruct-2507`).
    - GPU runtime (`torch`, `datasets`, `trl`, `unsloth`) lazy-loaded inside `run_training()`.

Outputs:
    - Saved LoRA adapter & tokenizer weights under `outputs/adapters/<skill>-copilot-lora/`.
    - Local run report `metrics.json` plus optional MLflow run & HuggingFace Hub upload.

Hardware Profiles:
    - A100-40GB (`bf16=True`): full BF16 LoRA (`load_in_4bit=False`), batch 4 x accum 4.
    - T4-16GB (`bf16=False`): QLoRA 4-bit + FP16 compute (`load_in_4bit=True`), batch 2 x accum 8.
"""

import json
import os
from collections.abc import Collection
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

IGNORE_INDEX = -100
BASE_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
# Verified from tokenizer_config.json: eos='<|im_end|>', pad='<|endoftext|>', no {% generation %}.
INSTRUCTION_PART = "<|im_start|>user\n"
RESPONSE_PART = "<|im_start|>assistant\n"
QWEN3_INSTRUCT_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)
LORA_TARGET_MODULES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
TRAIN_DATA_FILES: dict[str, tuple[str, str]] = {
    "sql": ("sql/sql_gretelai_train.jsonl", "sql/sql_gretelai_val.jsonl"),
    "python": ("python/py_opencodeinstruct_train.jsonl", "python/py_opencodeinstruct_val.jsonl"),
}


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters and runtime flags for LoRA/QLoRA fine-tuning."""

    skill: str = "sql"
    mode: str = "smoke"
    model_id: str = BASE_MODEL_ID
    data_dir: Path = Path("data/processed")
    output_dir: Path = Path("outputs/adapters")
    max_seq_len: int = 2048
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0  # Unsloth kernels run fastest with zero dropout.
    learning_rate: float = 2e-4
    per_device_batch_size: int = 4
    grad_accum_steps: int = 4
    packing: bool = True
    load_in_4bit: bool | None = None  # None auto-selects BF16 on Ampere+ or 4-bit on T4.
    seed: int = 42
    hf_repo_id: str | None = None
    max_steps: int | None = None
    num_train_epochs: float | None = None

    def __post_init__(self) -> None:
        if self.max_steps is None:
            object.__setattr__(self, "max_steps", 10 if self.mode == "smoke" else -1)
        if self.num_train_epochs is None:
            object.__setattr__(self, "num_train_epochs", 1.0 if self.mode == "smoke" else 2.0)


def resolve_hardware_settings(cfg: TrainConfig, bf16_supported: bool) -> dict[str, Any]:
    """Derive precision, quantization, batch, and packing flags for A100 vs. T4."""
    load_in_4bit = (not bf16_supported) if cfg.load_in_4bit is None else cfg.load_in_4bit
    if cfg.mode == "smoke":
        # Disable packing on tiny smoke datasets so all 10 optimizer steps actually execute.
        per_device = min(cfg.per_device_batch_size, 2)
        grad_accum = 1
        packing = False
    elif bf16_supported:
        per_device = cfg.per_device_batch_size
        grad_accum = cfg.grad_accum_steps
        packing = cfg.packing
    else:
        # Cap micro-batch on 16GB T4 GPUs while scaling grad accumulation to hold effective batch.
        effective_batch = cfg.per_device_batch_size * cfg.grad_accum_steps
        per_device = min(cfg.per_device_batch_size, 2)
        grad_accum = max(1, (effective_batch + per_device - 1) // per_device)
        packing = cfg.packing

    return {
        "bf16": bf16_supported,
        "fp16": not bf16_supported,
        "load_in_4bit": load_in_4bit,
        "per_device_batch_size": per_device,
        "grad_accum_steps": grad_accum,
        "packing": packing,
    }


def build_assistant_only_labels(
    input_ids: list[int],
    response_template_ids: list[int],
    ignore_index: int = IGNORE_INDEX,
) -> list[int]:
    """Mask prompt tokens and the assistant header with `ignore_index`, keeping answer tokens."""
    tpl_len = len(response_template_ids)
    if tpl_len == 0 or len(input_ids) < tpl_len:
        return [ignore_index] * len(input_ids)

    # Search from the end so forged assistant markers inside user input cannot unmask prompt loss.
    for idx in range(len(input_ids) - tpl_len, -1, -1):
        if input_ids[idx : idx + tpl_len] == response_template_ids:
            answer_start = idx + tpl_len
            return [ignore_index] * answer_start + list(input_ids[answer_start:])

    return [ignore_index] * len(input_ids)


def assert_no_think_tag(texts: Collection[str]) -> None:
    """Reject formatted chat rows containing `<think>` right after the assistant header."""
    bad_prefix = f"{RESPONSE_PART}<think>"
    if any(bad_prefix in text for text in texts):
        raise ValueError("Detected unexpected '<think>' prefix after assistant header.")


def _log_metrics_safely(
    cfg: TrainConfig,
    hw_settings: dict[str, Any],
    metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Persist run metrics locally to JSON and optionally log them to MLflow."""
    # Write metrics locally first so runs never lose results if MLflow is offline/unset.
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "metrics.json").write_text(
        json.dumps(
            {"config": asdict(cfg), "hardware": hw_settings, "metrics": metrics},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        return
    # Lazy-import MLflow so CPU tests without tracking URI avoid network/client setup.
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "devdesk-phase1-peft"))
    with mlflow.start_run(run_name=f"{cfg.skill}-{cfg.mode}-lora-r{cfg.lora_r}"):
        mlflow.log_params({k: str(v) for k, v in {**asdict(cfg), **hw_settings}.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})


def build_sft_config_kwargs(
    cfg: TrainConfig,
    hardware: dict[str, Any],
    output_dir: Path,
    supported_fields: Collection[str],
) -> dict[str, Any]:
    """Build SFTConfig keyword args compatible with both Transformers v4 and v5."""
    # Transformers v5 removed `warmup_ratio` and moved fractional warmup into `warmup_steps`.
    warmup_key = "warmup_ratio" if "warmup_ratio" in supported_fields else "warmup_steps"
    return {
        "output_dir": str(output_dir),
        "dataset_text_field": "text",
        "max_length": cfg.max_seq_len,
        "packing": hardware["packing"],
        "bf16": hardware["bf16"],
        "fp16": hardware["fp16"],
        "max_grad_norm": 1.0,
        "optim": "adamw_8bit",
        "learning_rate": cfg.learning_rate,
        "lr_scheduler_type": "cosine",
        warmup_key: 0.05,
        "per_device_train_batch_size": hardware["per_device_batch_size"],
        "gradient_accumulation_steps": hardware["grad_accum_steps"],
        "num_train_epochs": cfg.num_train_epochs,
        "max_steps": cfg.max_steps,
        "eval_strategy": "steps" if cfg.mode == "smoke" else "epoch",
        "eval_steps": 5 if cfg.mode == "smoke" else None,
        "logging_steps": 1 if cfg.mode == "smoke" else 5,
        "save_strategy": "no" if cfg.mode == "smoke" else "epoch",
        "seed": cfg.seed,
        "report_to": "none",
    }


def run_training(cfg: TrainConfig) -> dict[str, Any]:
    """Run LoRA/QLoRA SFT on a CUDA GPU (GPU libraries are lazy-imported for CPU safety)."""
    # Import Unsloth before trl/transformers/datasets so kernel patches apply cleanly.
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only

    # isort: split
    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    # Auto-detect BF16 support to switch cleanly between A100 BF16 and T4 4-bit FP16.
    hardware = resolve_hardware_settings(cfg, bf16_supported=torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if hardware["bf16"] else torch.float16
    adapter_out = cfg.output_dir / f"{cfg.skill}-copilot-lora"
    # Fail fast on SFTConfig schema mismatches before downloading/loading 4B weights.
    sft_args = SFTConfig(
        **build_sft_config_kwargs(cfg, hardware, adapter_out, SFTConfig.__dataclass_fields__)
    )

    train_rel, val_rel = TRAIN_DATA_FILES[cfg.skill]
    train_ds = load_dataset("json", data_files=str(cfg.data_dir / train_rel), split="train")
    val_ds = load_dataset("json", data_files=str(cfg.data_dir / val_rel), split="train")

    # Load frozen base weights + attach trainable LoRA matrices (~0.82% params) to 7 projections.
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_id,
        max_seq_length=cfg.max_seq_len,
        dtype=dtype,
        load_in_4bit=hardware["load_in_4bit"],
    )
    # Unsloth's mirror of Qwen3-4B-Instruct injects empty <think> blocks in chat_template.jinja;
    # enforce clean ChatML so LoRA learns '{' at token 1 and matches vLLM guided_json.
    tokenizer.chat_template = QWEN3_INSTRUCT_CHAT_TEMPLATE
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(LORA_TARGET_MODULES),
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )

    def format_chat(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        return {
            "text": [
                tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                for m in batch["messages"]
            ]
        }

    # Convert JSON `messages` lists into flat ChatML strings across the whole dataset in batches.
    train_ds = train_ds.map(format_chat, batched=True)
    val_ds = val_ds.map(format_chat, batched=True)
    assert_no_think_tag(train_ds["text"][:5])
    assert_no_think_tag(val_ds["text"][:5])
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=sft_args,
    )
    # Apply -100 assistant-only loss masking inside the trainer collator before training starts.
    trainer = train_on_responses_only(
        trainer,
        instruction_part=INSTRUCTION_PART,
        response_part=RESPONSE_PART,
    )

    # Merge train and validation metric dicts, then save only the lightweight LoRA adapter (~63MB).
    metrics = {**trainer.train().metrics, **trainer.evaluate()}

    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    _log_metrics_safely(cfg, hardware, metrics, adapter_out)
    if cfg.hf_repo_id and cfg.mode == "full":
        model.push_to_hub(cfg.hf_repo_id, token=os.getenv("HF_TOKEN"))
        tokenizer.push_to_hub(cfg.hf_repo_id, token=os.getenv("HF_TOKEN"))
    return metrics
