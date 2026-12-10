"""Turn the two selected PDFs into ordered paper blocks with stable ids."""

from __future__ import annotations

import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[1]
HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?("
    r"abstract|introduction|related work|background|method|methods|"
    r"experimental setup|experiments|results|evaluation|analysis|discussion|"
    r"conclusion|conclusions|limitations|references|appendix|acknowledgments"
    r")\b",
    re.IGNORECASE,
)


def clean(text: str) -> str:
    text = text.replace("\u00ad", "")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def is_noise(text: str) -> bool:
    if re.fullmatch(r"\d{1,4}", text):
        return True
    if len(text) < 40 and "Association for Computational Linguistics" in text:
        return True
    if len(text) < 25 and text.lower().startswith("proceedings of"):
        return True
    return False


def kind_for(text: str, heading: bool) -> str:
    if heading:
        return "heading"
    lowered = text.lower()
    if lowered.startswith(("figure ", "fig.", "table ")):
        return "caption"
    digits = sum(character.isdigit() for character in text)
    lines = text.count("\n") + 1
    if digits > 25 and (digits / max(len(text), 1) > 0.08 or lines >= 4):
        return "table"
    return "text"


def page_reading_order(page: fitz.Page) -> list[str]:
    width = page.rect.width
    pieces = []
    for block in page.get_text("blocks"):
        x0, y0, x1, y1, text, _block_no, block_type = block[:7]
        if block_type != 0:
            continue
        cleaned = clean(text)
        if not cleaned or is_noise(cleaned):
            continue
        column = 0 if (x0 + x1) / 2 < width * 0.5 else 1
        pieces.append((column, y0, cleaned))
    pieces.sort(key=lambda item: (item[0], item[1]))
    return [text for _column, _y0, text in pieces]


def build(pdf_path: Path, paper_id: str, title: str, source: dict) -> dict:
    document = fitz.open(pdf_path)
    blocks = []
    section = "Front matter"
    pending = ""
    for page_index, page in enumerate(document, start=1):
        for piece in page_reading_order(page):
            heading_match = HEADING_RE.match(piece.replace("\n", " "))
            is_heading = bool(heading_match) and len(piece) < 90
            if is_heading:
                if pending:
                    blocks.append((section, page_index, pending))
                    pending = ""
                section = heading_match.group(1).title()
                blocks.append((section, page_index, piece.replace("\n", " ")))
                continue
            chunk = piece.replace("\n", " ")
            if pending and len(pending) + len(chunk) < 900:
                pending = f"{pending} {chunk}"
            else:
                if pending:
                    blocks.append((section, page_index, pending))
                pending = chunk
    if pending:
        blocks.append((section, document.page_count, pending))

    packed = []
    for index, (section, page, text) in enumerate(blocks, start=1):
        heading = bool(HEADING_RE.match(text)) and len(text) < 90
        packed.append(
            {
                "bid": f"b{index:03d}",
                "kind": kind_for(text, heading),
                "section": section,
                "page": page,
                "text": text,
            }
        )
    return {"paper_id": paper_id, "title": title, "source": source, "blocks": packed}


PAPERS = [
    {
        "pdf": ROOT / "2505.16518v3.pdf",
        "paper_id": "cub",
        "title": "CUB: Benchmarking Context Utilisation Techniques for Language Models",
        "source": {
            "url": "https://arxiv.org/abs/2505.16518",
            "authors": [
                "Lovisa Hagström",
                "Youna Kim",
                "Haeun Yu",
                "Sang-goo Lee",
                "Richard Johansson",
                "Hyunsoo Cho",
                "Isabelle Augenstein",
            ],
            "year": 2026,
        },
    },
    {
        "pdf": ROOT / "2025.findings-acl.472.pdf",
        "paper_id": "hellaswag_pro",
        "title": "HellaSwag-Pro: A Large-Scale Bilingual Benchmark for Evaluating the Robustness of LLMs in Commonsense Reasoning",
        "source": {
            "url": "https://aclanthology.org/2025.findings-acl.472/",
            "authors": [
                "Xiaoyuan Li",
                "Moxin Li",
                "Rui Men",
                "Yichang Zhang",
                "Keqin Bao",
                "Wenjie Wang",
                "Fuli Feng",
                "Dayiheng Liu",
                "Junyang Lin",
            ],
            "year": 2025,
        },
    },
]


def main() -> None:
    out_dir = ROOT / "data" / "papers"
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in PAPERS:
        paper = build(spec["pdf"], spec["paper_id"], spec["title"], spec["source"])
        path = out_dir / f"{spec['paper_id']}.json"
        path.write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{path.name}: {len(paper['blocks'])} blocks, {spec['pdf'].name}")


if __name__ == "__main__":
    main()
