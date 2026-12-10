"""Rank every block of a paper against a claim. No evidence list is provided."""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def retrieve(blocks: list[dict], claim: str, k: int = 8) -> list[dict]:
    """BM25 over the full paper, with an extra bonus when a claim number is present."""
    documents = [tokenize(block.get("text", "")) for block in blocks]
    if not documents:
        return []
    document_frequency: Counter[str] = Counter()
    for document in documents:
        document_frequency.update(set(document))
    total = len(documents)
    average_length = sum(len(document) for document in documents) / total
    query_terms = tokenize(claim)
    query_numbers = NUMBER_RE.findall(claim)
    k1 = 1.5
    b = 0.75
    ranked: list[tuple[float, dict]] = []
    for block, document in zip(blocks, documents):
        frequency = Counter(document)
        length = len(document) or 1
        score = 0.0
        for term in query_terms:
            if term not in frequency:
                continue
            idf = math.log(1 + (total - document_frequency[term] + 0.5) / (document_frequency[term] + 0.5))
            term_frequency = frequency[term]
            denominator = term_frequency + k1 * (1 - b + b * length / average_length)
            score += idf * (term_frequency * (k1 + 1)) / denominator
        text = block.get("text", "")
        for number in query_numbers:
            if number in text:
                score += 1.5
        ranked.append((score, block))
    ranked.sort(key=lambda item: (-item[0], item[1]["bid"]))
    results = []
    for score, block in ranked[:k]:
        results.append(
            {
                "bid": block["bid"],
                "score": round(score, 4),
                "section": block.get("section", ""),
                "page": block.get("page"),
                "kind": block.get("kind", "text"),
                "text": block.get("text", ""),
            }
        )
    return results
