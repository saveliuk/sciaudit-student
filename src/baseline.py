"""One-pass LLM. Retrieval only selects a fixed context budget; there is no self-check."""

from __future__ import annotations

from src.llm import coerce_prediction, complete_json, format_blocks, recover_eids
from src.retrieval import retrieve

SYSTEM = """You check one scientific claim against excerpts from the same paper.
Use only the excerpts. Do not use outside knowledge.
Choose one verdict:
- warranted: the excerpts support the claim as stated, including its numbers and scope
- overclaimed: the excerpts support a narrower or weaker statement than the claim
- contradicted: the excerpts say the opposite
- insufficient: the excerpts do not contain enough evidence either way
predicted_eids must list the bracket ids, such as b003, of the excerpts you use. Leave it empty only when the verdict is insufficient.
issue_tags may be empty or contain any of: numerical_inconsistency, unsupported_generalization, evidence_missing_or_incomplete, comparison_not_supported, mismatched_experimental_conditions, other.
Return JSON with keys verdict, confidence, predicted_eids, issue_tags, rationale_short.
confidence is a number from 0 to 1. rationale_short is one or two sentences.
"""


def run_baseline(paper: dict, instance: dict, k: int = 8) -> tuple[dict, dict]:
    claim = instance["claim"]["text"]
    candidates = retrieve(paper["blocks"], claim, k=k)
    allowed = {block["bid"] for block in paper["blocks"]}
    user = f"CLAIM:\n{claim}\n\nEXCERPTS:\n{format_blocks(candidates)}"
    raw = recover_eids(complete_json(SYSTEM, user), candidates)
    prediction = coerce_prediction(instance["instance_id"], raw, allowed)
    trace = {
        "method": "baseline",
        "instance_id": instance["instance_id"],
        "context_bids": [item["bid"] for item in candidates],
        "context_chars": sum(len(item["text"]) for item in candidates),
        "paper_blocks": len(paper["blocks"]),
        "llm_calls": 1,
        "raw": raw,
    }
    return prediction, trace
