"""Claim evaluator with three separate stages: retrieve, verify, self-check."""

from __future__ import annotations

from src.llm import coerce_prediction, complete_json, format_blocks, recover_eids
from src.retrieval import retrieve

VERIFY_SYSTEM = """You verify a scientific claim using only the retrieved excerpts from the same paper.
Do not use outside knowledge. The excerpts were retrieved automatically and may include irrelevant blocks.
Choose one verdict:
- warranted: the excerpts support the claim as stated, including its numbers and scope
- overclaimed: the excerpts support a narrower or weaker statement than the claim
- contradicted: the excerpts say the opposite
- insufficient: the excerpts do not contain enough evidence either way
predicted_eids must list the bracket ids, such as b003, of the excerpts that support the verdict. Leave it empty only when the verdict is insufficient.
issue_tags may be empty or contain any of: numerical_inconsistency, unsupported_generalization, evidence_missing_or_incomplete, comparison_not_supported, mismatched_experimental_conditions, other.
Return JSON with keys verdict, confidence, predicted_eids, issue_tags, rationale_short.
confidence is a number from 0 to 1. rationale_short is one or two sentences.
"""

CHECK_SYSTEM = """You are a separate checker. You did not write the draft verdict.
Re-read the claim and the exact block texts. Check three things:
1. Every cited bid is in the block list and its text is about this claim.
2. Every number in the claim appears in a cited block, or the verdict must not be warranted.
3. The verdict is not stronger than the cited text. A result limited to one dataset cannot support an unrestricted claim.
If the draft is right, return it unchanged. If not, return a corrected verdict and a corrected predicted_eids list drawn only from the blocks below.
Return JSON with keys verdict, confidence, predicted_eids, issue_tags, rationale_short, changed.
changed is true only when you modify the verdict or the bid list.
"""


def run_agent(paper: dict, instance: dict, k: int = 8) -> tuple[dict, dict]:
    claim = instance["claim"]["text"]
    allowed = {block["bid"] for block in paper["blocks"]}
    candidates = retrieve(paper["blocks"], claim, k=k)
    draft_raw = recover_eids(
        complete_json(
            VERIFY_SYSTEM,
            f"CLAIM:\n{claim}\n\nEXCERPTS:\n{format_blocks(candidates)}",
        ),
        candidates,
    )
    draft = coerce_prediction(instance["instance_id"], draft_raw, allowed)
    cited = [item for item in candidates if item["bid"] in set(draft["predicted_eids"])]
    # The checker sees every retrieved block, so it can drop a bad citation or switch to a better one.
    check_raw = recover_eids(
        complete_json(
            CHECK_SYSTEM,
            "CLAIM:\n"
            f"{claim}\n\n"
            "DRAFT:\n"
            f"{draft['verdict']}\n"
            f"bids: {draft['predicted_eids']}\n"
            f"rationale: {draft['rationale_short']}\n\n"
            f"BLOCKS:\n{format_blocks(candidates)}",
        ),
        candidates,
    )
    final = coerce_prediction(instance["instance_id"], check_raw, allowed)
    trace = {
        "method": "agent",
        "instance_id": instance["instance_id"],
        "retrieval": [
            {"bid": item["bid"], "score": item["score"], "page": item["page"], "section": item["section"]}
            for item in candidates
        ],
        "context_chars": sum(len(item["text"]) for item in candidates),
        "paper_blocks": len(paper["blocks"]),
        "llm_calls": 2,
        "draft": draft,
        "draft_cited_found": [item["bid"] for item in cited],
        "self_check_raw": check_raw,
        "self_check_changed": final["verdict"] != draft["verdict"] or final["predicted_eids"] != draft["predicted_eids"],
    }
    return final, trace
