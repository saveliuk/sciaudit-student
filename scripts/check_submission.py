"""Check that the submission directory contains the expected JSONL files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation import validate_inputs, validate_predictions

REQUIRED = (
    "paper_sources.jsonl",
    "inputs.jsonl",
    "manual.jsonl",
    "llm_raw.jsonl",
    "llm_corrected.jsonl",
    "agent_raw.jsonl",
    "agent_corrected.jsonl",
    "reviews.jsonl",
    "final_annotations.jsonl",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    args = parser.parse_args()
    directory = args.data_dir if args.data_dir.is_absolute() else ROOT / args.data_dir
    missing = [name for name in REQUIRED if not (directory / name).exists()]
    errors = [f"missing {name}" for name in missing]
    inputs = directory / "inputs.jsonl"
    if inputs.exists() and inputs.stat().st_size:
        errors.extend(validate_inputs(inputs))
    for name in ("llm_raw.jsonl", "agent_raw.jsonl"):
        path = directory / name
        if path.exists() and path.stat().st_size and inputs.exists():
            errors.extend(validate_predictions(path, inputs))
    if errors:
        for error in errors:
            print(error)
        raise SystemExit(1)
    print(f"ok {directory}")


if __name__ == "__main__":
    main()
