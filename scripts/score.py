"""Compare predicted block ids and verdicts with a gold annotation file."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_jsonl(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def evidence_sets(record: dict) -> set[str]:
    values = record.get("supporting_eids", record.get("predicted_eids", []))
    return set(values or [])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    args = parser.parse_args()
    gold_path = args.gold if args.gold.is_absolute() else ROOT / args.gold
    pred_path = args.pred if args.pred.is_absolute() else ROOT / args.pred
    gold = {row["instance_id"]: row for row in read_jsonl(gold_path)}
    pred = {row["instance_id"]: row for row in read_jsonl(pred_path)}
    shared = sorted(set(gold) & set(pred))
    if not shared:
        raise SystemExit("no shared instance_id values")

    true_positive = false_positive = false_negative = 0
    verdict_hits = 0
    confusion: Counter[str] = Counter()
    for instance_id in shared:
        gold_ids = evidence_sets(gold[instance_id])
        pred_ids = evidence_sets(pred[instance_id])
        true_positive += len(gold_ids & pred_ids)
        false_positive += len(pred_ids - gold_ids)
        false_negative += len(gold_ids - pred_ids)
        gold_verdict = gold[instance_id].get("verdict")
        pred_verdict = pred[instance_id].get("verdict")
        if gold_verdict == pred_verdict:
            verdict_hits += 1
        confusion[f"{gold_verdict}->{pred_verdict}"] += 1

    precision_den = true_positive + false_positive
    recall_den = true_positive + false_negative
    precision = true_positive / precision_den if precision_den else 0.0
    recall = true_positive / recall_den if recall_den else 0.0
    print(f"instances {len(shared)}")
    print(f"evidence_precision {true_positive}/{precision_den} = {precision:.3f}")
    print(f"evidence_recall {true_positive}/{recall_den} = {recall:.3f}")
    print(f"verdict_accuracy {verdict_hits}/{len(shared)} = {verdict_hits / len(shared):.3f}")
    for key, count in sorted(confusion.items()):
        print(f"verdict {key} {count}")


if __name__ == "__main__":
    main()
