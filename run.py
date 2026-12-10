"""Run the one-pass baseline or the three-stage claim evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.agent import run_agent
from src.baseline import run_baseline
from src.paper_loader import ROOT, load_paper

RUNNERS = {"baseline": run_baseline, "agent": run_agent}


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Check scientific claims against a full paper.")
    parser.add_argument("--method", required=True, choices=sorted(RUNNERS))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--k", type=int, default=8, help="How many retrieved blocks are shown to the model.")
    args = parser.parse_args()

    instances = read_jsonl(args.input if args.input.is_absolute() else ROOT / args.input)
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = RUNNERS[args.method]
    papers: dict[str, dict] = {}

    with output_path.open("w", encoding="utf-8") as handle:
        for index, instance in enumerate(instances, start=1):
            article = instance["article_path"]
            if article not in papers:
                papers[article] = load_paper(article)
            print(f"[{index}/{len(instances)}] {args.method} {instance['instance_id']}", flush=True)
            prediction, trace = runner(papers[article], instance, k=args.k)
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            log_path = log_dir / f"{args.method}_{instance['instance_id']}.json"
            log_path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  {prediction['verdict']} {prediction['predicted_eids']}", flush=True)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
