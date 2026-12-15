"""Stream and inspect HuggingFace datasets or local JSONL files without full downloads.

Uses `streaming=True` to fetch only the first `--n` records, keeping disk and RAM footprint
minimal on CPU-only development machines.

Examples:
    uv run python -m scripts.preview_datasets --catalog
    uv run python -m scripts.preview_datasets --dataset nvidia/OpenCodeInstruct --n 2
    uv run python -m scripts.preview_datasets --dataset evalplus/mbppplus --split test --n 2
    uv run python -m scripts.preview_datasets --local data/processed/sql/sql_gretelai_train.jsonl
"""

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi

RECOMMENDED_CATALOG: dict[str, list[str]] = {
    "SQL (Train & Eval)": [
        "gretelai/synthetic_text_to_sql",
        "seeklhy/SynSQL-2.5M",
        "trl-lab/SQaLe-text-to-SQL-dataset",
        "xlangai/spider",
        "birdsql/bird_sql_dev_20251106",
    ],
    "Python SFT (Train)": [
        "nvidia/OpenCodeInstruct",
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "OpenCoder-LLM/opc-sft-stage2",
    ],
    "Python Benchmark (Eval)": [
        "google-research-datasets/mbpp",
        "evalplus/mbppplus",
        "evalplus/humanevalplus",
        "bigcode/bigcodebench",
    ],
}


def truncate_value(value: Any, max_chars: int) -> Any:
    """Truncate long nested values so terminal previews stay readable."""
    if isinstance(value, str):
        return value if len(value) <= max_chars else value[:max_chars] + " ... [truncated]"
    if isinstance(value, list):
        return [truncate_value(item, max_chars) for item in value[:5]]
    if isinstance(value, dict):
        return {k: truncate_value(v, max_chars) for k, v in value.items()}
    return value


def show_catalog() -> None:
    """Query 30-day downloads, likes, and update timestamps from HuggingFace Hub."""
    # Query Hub metadata only without downloading dataset payloads.
    api = HfApi()
    for group, dataset_ids in RECOMMENDED_CATALOG.items():
        print(f"\n=== {group} ===")
        for dataset_id in dataset_ids:
            try:
                info = api.dataset_info(dataset_id)
                updated = str(info.last_modified)[:10]
                print(
                    f"  {info.id:40s} | dl_30d={info.downloads:>7} | "
                    f"likes={info.likes:>4} | gated={str(info.gated):5s} | updated={updated}"
                )
            except Exception as exc:
                print(f"  {dataset_id:40s} | ERROR: {type(exc).__name__}")


def preview_hf_dataset(
    dataset_id: str,
    config: str | None,
    split: str | None,
    num_samples: int,
    max_chars: int,
    save_json: Path | None,
) -> None:
    """Inspect schema and the first `num_samples` rows via HuggingFace streaming."""
    configs = get_dataset_config_names(dataset_id)
    selected_config = config or (configs[0] if configs else None)
    splits = get_dataset_split_names(dataset_id, selected_config)
    selected_split = split or splits[0]

    print(f"Dataset : {dataset_id}")
    print(f"Configs : {configs} (selected: {selected_config})")
    print(f"Splits  : {splits} (selected: {selected_split})")

    # Stream rows lazily so multi-GB datasets never fill local disk or 16GB RAM.
    stream = load_dataset(dataset_id, selected_config, split=selected_split, streaming=True)
    samples: list[dict[str, Any]] = []
    for idx, row in enumerate(stream):
        if idx >= num_samples:
            break
        samples.append(dict(row))

    if samples:
        print(f"Columns : {list(samples[0].keys())}")
    for idx, sample in enumerate(samples, start=1):
        print(f"\n--- Sample #{idx} ---")
        formatted = truncate_value(sample, max_chars)
        print(json.dumps(formatted, indent=2, ensure_ascii=False))

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(
            json.dumps(samples, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"\nSaved {len(samples)} full sample(s) to: {save_json}")


def preview_local_jsonl(path: Path, num_samples: int, max_chars: int) -> None:
    """Print the first `num_samples` records from a local `.jsonl` file."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle, start=1):
            if idx > num_samples:
                break
            record = json.loads(line)
            print(f"\n--- Local Sample #{idx} ({path}) ---")
            print(json.dumps(truncate_value(record, max_chars), indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream & preview HuggingFace datasets or local JSONL files."
    )
    parser.add_argument("--catalog", action="store_true", help="Show HuggingFace stats table.")
    parser.add_argument("--dataset", type=str, help="HuggingFace dataset ID to preview.")
    parser.add_argument("--config", type=str, default=None, help="Config name (default: first).")
    parser.add_argument("--split", type=str, default=None, help="Split name (default: first).")
    parser.add_argument("--local", type=Path, default=None, help="Path to local .jsonl file.")
    parser.add_argument("--n", type=int, default=2, help="Number of samples to show (default: 2).")
    parser.add_argument(
        "--max-chars", type=int, default=350, help="Max characters printed per field."
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Optional path to save un-truncated samples as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    if args.catalog:
        show_catalog()
    elif args.dataset:
        preview_hf_dataset(
            args.dataset, args.config, args.split, args.n, args.max_chars, args.save_json
        )
    elif args.local:
        preview_local_jsonl(args.local, args.n, args.max_chars)
    else:
        print("Pass `--catalog`, `--dataset <hf_id>`, or `--local <path.jsonl>`.")


if __name__ == "__main__":
    main()
