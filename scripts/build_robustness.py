"""Build meaning-preserving claim paraphrases and a reflowed copy of each paper.

The second participant still has to confirm that each paraphrase keeps the
original meaning. Until then semantic_equivalence_checked stays false.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PARAPHRASES = {
    "cub_01": "In real-world RAG, most existing context-utilisation methods do not cope with every context type.",
    "cub_03": "On NQ, fine-tuning Qwen 7B reaches the same context-utilisation performance as the untouched Qwen 32B.",
    "cub_04": "On conflicting CounterFact contexts, Prompting, PH3 +context, and Fine-tuning push LMs that were below a perfect BCU score up to about 1.0.",
    "cub_06": "For conflicting CounterFact contexts, instruction-tuning hurts performance, with ρ ≤ −0.36.",
    "hellaswag_02": "Of the LLMs that were evaluated, GPT-4o has the highest robustness.",
    "hellaswag_04": "Negative transformation is the hardest variant type, and its average accuracy is only 9.01%.",
    "hellaswag_05": "GPT-4o and Qwen-Max, both closed-source, succeed on both HellaSwag and HellaSwag-Pro in 69% of cases.",
    "hellaswag_06": "Robustness can be improved by adding chain-of-thought reasoning and few-shot demonstrations.",
}


def reflow(text: str) -> str:
    words = text.split()
    lines = [" ".join(words[index : index + 12]) for index in range(0, len(words), 12)]
    return "\n".join(lines)


def main() -> None:
    inputs = [
        json.loads(line)
        for line in (ROOT / "data/submission/inputs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {row["instance_id"]: row for row in inputs}
    out_papers = ROOT / "data/robustness/papers"
    out_papers.mkdir(parents=True, exist_ok=True)
    rewritten = {}
    for paper_id in ("cub", "hellaswag_pro"):
        paper = json.loads((ROOT / "data/papers" / f"{paper_id}.json").read_text(encoding="utf-8"))
        for block in paper["blocks"]:
            block["text"] = reflow(block["text"])
        path = out_papers / f"{paper_id}_reflow.json"
        path.write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8")
        rewritten[paper_id] = f"data/robustness/papers/{paper_id}_reflow.json"
        original = json.loads((ROOT / "data/papers" / f"{paper_id}.json").read_text(encoding="utf-8"))
        original_numbers = set(re.findall(r"\d+(?:\.\d+)?", "\n".join(block["text"] for block in original["blocks"])))
        new_numbers = set(re.findall(r"\d+(?:\.\d+)?", "\n".join(block["text"] for block in paper["blocks"])))
        if original_numbers != new_numbers:
            raise SystemExit(f"reflow changed numbers in {paper_id}")

    input_lines = []
    manifest_lines = []
    for source_id, paraphrase in PARAPHRASES.items():
        source = by_id[source_id]
        for transformation, text, article in (
            ("claim_paraphrase", paraphrase, source["article_path"]),
            ("article_format", source["claim"]["text"], rewritten[source["paper_id"]]),
        ):
            variant_id = f"{source_id}__{transformation}"
            input_lines.append(
                {
                    "instance_id": variant_id,
                    "paper_id": source["paper_id"],
                    "article_path": article,
                    "claim": {
                        "text": text,
                        "claim_type": source["claim"]["claim_type"],
                        "source_location": source["claim"]["source_location"],
                    },
                }
            )
            manifest_lines.append(
                {
                    "source_instance_id": source_id,
                    "variant_instance_id": variant_id,
                    "transformation": transformation,
                    "semantic_equivalence_checked": transformation == "article_format",
                    "checked_by": "format_preserves_tokens" if transformation == "article_format" else "pending_second_participant",
                }
            )
    robustness = ROOT / "data/robustness"
    (robustness / "inputs.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in input_lines) + "\n",
        encoding="utf-8",
    )
    (robustness / "manifest.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in manifest_lines) + "\n",
        encoding="utf-8",
    )
    print(f"robustness inputs {len(input_lines)}")


if __name__ == "__main__":
    main()
