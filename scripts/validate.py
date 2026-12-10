"""Validate a paper JSON, an input JSONL, or a prediction JSONL."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.validation import validate_inputs, validate_paper, validate_predictions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["paper", "input", "prediction"])
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, help="Required for prediction checks against block ids.")
    args = parser.parse_args()
    path = args.path if args.path.is_absolute() else ROOT / args.path
    if args.kind == "paper":
        errors = validate_paper(path)
    elif args.kind == "input":
        errors = validate_inputs(path)
    else:
        if args.inputs is None:
            raise SystemExit("--inputs is required when --kind prediction")
        inputs = args.inputs if args.inputs.is_absolute() else ROOT / args.inputs
        errors = validate_predictions(path, inputs)
    if errors:
        for error in errors:
            print(error)
        raise SystemExit(1)
    print(f"ok {path}")


if __name__ == "__main__":
    main()
