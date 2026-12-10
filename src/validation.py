"""Schema checks and a guarantee that cited block ids exist in the paper."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from src.paper_loader import ROOT, load_paper, resolve_path

SCHEMAS = ROOT / "schemas"


def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS / name).read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


def _lines(path: Path) -> list[dict]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not JSON") from exc
    return records


def validate_paper(path: Path) -> list[str]:
    paper = json.loads(path.read_text(encoding="utf-8"))
    errors = [error.message for error in _validator("paper.schema.json").iter_errors(paper)]
    bids = [block["bid"] for block in paper.get("blocks") or []]
    if len(bids) != len(set(bids)):
        errors.append("duplicate bid values")
    return errors


def validate_inputs(path: Path) -> list[str]:
    validator = _validator("claim_input.schema.json")
    errors = []
    seen = set()
    for record in _lines(path):
        errors.extend(error.message for error in validator.iter_errors(record))
        instance_id = record.get("instance_id")
        if instance_id in seen:
            errors.append(f"duplicate instance_id {instance_id}")
        seen.add(instance_id)
        article = resolve_path(record.get("article_path", ""))
        if not article.exists():
            errors.append(f"{instance_id}: missing article {record.get('article_path')}")
    return errors


def validate_predictions(path: Path, inputs_path: Path | None) -> list[str]:
    validator = _validator("prediction.schema.json")
    errors = []
    papers: dict[str, set[str]] = {}
    expected: set[str] = set()
    if inputs_path is not None:
        for record in _lines(inputs_path):
            expected.add(record["instance_id"])
            article = record["article_path"]
            if article not in papers:
                papers[article] = {block["bid"] for block in load_paper(article)["blocks"]}
        inputs_by_id = {record["instance_id"]: record for record in _lines(inputs_path)}
    else:
        inputs_by_id = {}
    seen = set()
    for record in _lines(path):
        errors.extend(error.message for error in validator.iter_errors(record))
        instance_id = record.get("instance_id")
        if instance_id in seen:
            errors.append(f"duplicate prediction {instance_id}")
        seen.add(instance_id)
        source = inputs_by_id.get(instance_id)
        if source is None:
            if expected:
                errors.append(f"prediction {instance_id} has no input row")
            continue
        allowed = papers[source["article_path"]]
        for bid in record.get("predicted_eids") or []:
            if bid not in allowed:
                errors.append(f"{instance_id}: unknown bid {bid}")
    missing = expected - seen
    for instance_id in sorted(missing):
        errors.append(f"missing prediction for {instance_id}")
    return errors
