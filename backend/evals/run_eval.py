"""CLI runner to generate predictions on Kaggle 2x T4 and grade SQL/Python quality gates."""

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.evals.eval_python import evaluate_python_sample, summarize_python_results
from backend.evals.eval_sql import evaluate_sql_sample, summarize_sql_results

DEFAULT_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_DATA_PATHS: dict[str, Path] = {
    "sql": Path("data/processed/sql/sql_gretelai_test.jsonl"),
    "python": Path("data/processed/python/py_mbppplus_test.jsonl"),
}
EVALUATORS: dict[str, tuple[Any, Any]] = {
    "sql": (evaluate_sql_sample, summarize_sql_results),
    "python": (evaluate_python_sample, summarize_python_results),
}


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read UTF-8 JSONL rows from disk, optionally capping to the first `limit` rows."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[:limit] if limit is not None else rows


def load_predictions_file(path: Path, limit: int | None = None) -> list[tuple[str, int | None]]:
    """Load pre-generated `(raw_output, output_tokens)` pairs for offline CPU re-grading."""
    rows = load_jsonl(path, limit=limit)
    return [(row["raw_output"], row.get("output_tokens")) for row in rows]


def generate_predictions(
    samples: list[dict[str, Any]],
    model_id: str,
    adapter_id: str | None = None,
    load_in_4bit: bool = False,
    batch_size: int = 8,
    max_new_tokens: int = 512,
) -> list[tuple[str, int]]:
    """Run batched greedy generation on GPU (lazy-imports torch/transformers for CPU safety)."""
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        PreTrainedModel,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Left-padding is mandatory for batched causal generation so prompts align at generation start.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {"device_map": {"": 0}, "torch_dtype": torch.float16}
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    # Disable Transformers v5 Hub kernels to avoid multi-process sigstore TUF races on 2x T4.
    if hasattr(PreTrainedModel, "set_use_kernels"):
        model_kwargs["use_kernels"] = False

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    if adapter_id:
        model = PeftModel.from_pretrained(model, adapter_id)
        if not load_in_4bit:
            model = model.merge_and_unload()
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(s["messages"], tokenize=False, add_generation_prompt=True)
        for s in samples
    ]
    outputs: list[tuple[str, int]] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            gen_tokens = generated[:, prompt_len:]
            for row_ids in gen_tokens:
                non_pad = int((row_ids != tokenizer.pad_token_id).sum().item())
                text = tokenizer.decode(row_ids, skip_special_tokens=True).strip()
                outputs.append((text, non_pad))
    return outputs


def grade_predictions(
    skill: str,
    samples: list[dict[str, Any]],
    predictions: list[tuple[str, int | None]],
    timeout_sec: float = 5.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Grade all `(raw_output, output_tokens)` pairs and build JSON-serializable reports."""
    evaluate_fn, summarize_fn = EVALUATORS[skill]
    results = [
        evaluate_fn(sample, raw_out, output_tokens=out_toks, timeout_sec=timeout_sec)
        for sample, (raw_out, out_toks) in zip(samples, predictions, strict=True)
    ]
    summary = summarize_fn(results)
    if skill == "sql":
        populated = [
            r for s, r in zip(samples, results, strict=True) if "INSERT" in s["sql_context"].upper()
        ]
        summary["populated_samples"] = len(populated)
        summary["sqlite_ex_populated_only_pct"] = (
            round(100.0 * sum(r.exec_match for r in populated) / len(populated), 2)
            if populated
            else 0.0
        )

    records = [
        {"raw_output": raw_out, **asdict(res)}
        for res, (raw_out, _) in zip(results, predictions, strict=True)
    ]
    return records, summary


def _resolve_hf_revision(repo_id: str | None) -> str | None:
    """Best-effort Hugging Face Hub commit SHA lookup (returns None offline or when unset)."""
    if not repo_id:
        return None
    try:
        from huggingface_hub import HfApi

        return HfApi().model_info(repo_id).sha
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run DevDesk-AI offline or Kaggle quality eval.")
    parser.add_argument("--skill", choices=list(EVALUATORS), required=True)
    parser.add_argument("--data-path", type=Path, default=None)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter-id", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--timeout-sec", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--predictions-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evals"))
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data_path or DEFAULT_DATA_PATHS[args.skill]
    samples = load_jsonl(data_path, limit=args.limit)

    if args.predictions_file:
        predictions = load_predictions_file(args.predictions_file, limit=args.limit)
    else:
        predictions = generate_predictions(
            samples=samples,
            model_id=args.model_id,
            adapter_id=args.adapter_id,
            load_in_4bit=args.load_in_4bit,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )

    records, summary = grade_predictions(
        args.skill, samples, predictions, timeout_sec=args.timeout_sec
    )
    summary["skill"] = args.skill
    summary["model_id"] = args.model_id
    summary["adapter_id"] = args.adapter_id
    summary["adapter_revision"] = (
        None if args.predictions_file else _resolve_hf_revision(args.adapter_id)
    )
    summary["load_in_4bit"] = args.load_in_4bit
    summary["data_path"] = data_path.as_posix()
    summary["max_new_tokens"] = args.max_new_tokens
    summary["evaluated_at_utc"] = datetime.now(UTC).isoformat()

    run_name = args.run_name or f"{args.skill}_{'lora' if args.adapter_id else 'base'}"
    out_dir = args.output_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "predictions.jsonl").write_text(
        "\n".join(json.dumps(rec, ensure_ascii=False) for rec in records) + "\n",
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
