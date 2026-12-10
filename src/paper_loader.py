"""Load a paper JSON and resolve paths from the repository root."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(article_path: str) -> Path:
    path = Path(article_path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def load_paper(article_path: str) -> dict:
    path = resolve_path(article_path)
    paper = json.loads(path.read_text(encoding="utf-8"))
    bids = [block["bid"] for block in paper["blocks"]]
    if len(bids) != len(set(bids)):
        raise ValueError(f"Duplicate block ids in {path}")
    paper["_path"] = str(path.relative_to(ROOT))
    return paper


def block_index(paper: dict) -> dict[str, dict]:
    return {block["bid"]: block for block in paper["blocks"]}
