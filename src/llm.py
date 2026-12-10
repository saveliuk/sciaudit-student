"""One JSON call to a local Ollama model. Each agent stage calls this separately."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "gemma3:12b"

VERDICTS = ("warranted", "overclaimed", "contradicted", "insufficient")
ISSUE_TAGS = (
    "numerical_inconsistency",
    "unsupported_generalization",
    "evidence_missing_or_incomplete",
    "comparison_not_supported",
    "mismatched_experimental_conditions",
    "other",
)


def complete_json(system: str, user: str, num_ctx: int = 8192) -> dict:
    payload = {
        "model": MODEL,
        "stream": False,
        "format": "json",
        "keep_alive": "20m",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 700},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    last_content = ""
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=240) as response:
                body = json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc
        last_content = body.get("message", {}).get("content") or ""
        parsed = _parse_json_object(last_content)
        if parsed is not None:
            return parsed
    return {
        "verdict": "insufficient",
        "confidence": 0,
        "predicted_eids": [],
        "issue_tags": ["other"],
        "rationale_short": "The model returned invalid JSON.",
    }


def _parse_json_object(content: str) -> dict | None:
    content = content.strip()
    if not content:
        return None
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(content[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def recover_eids(raw: dict, candidates: list[dict]) -> dict:
    """If the model quotes a block but forgets its id, attach that id."""
    if raw.get("predicted_eids"):
        return raw
    rationale = re.sub(r"\s+", "", str(raw.get("rationale_short") or "").lower())
    found = []
    for block in candidates:
        compact = re.sub(r"\s+", "", block.get("text", "").lower())
        window = compact[:80] if len(compact) <= 120 else compact[30:110]
        if len(window) >= 40 and window in rationale:
            found.append(block["bid"])
    if not found:
        return raw
    updated = dict(raw)
    updated["predicted_eids"] = found
    return updated


def coerce_prediction(instance_id: str, raw: dict, allowed_bids: set[str]) -> dict:
    verdict = raw.get("verdict")
    if verdict not in VERDICTS:
        verdict = "insufficient"
    predicted: list[str] = []
    for bid in raw.get("predicted_eids") or []:
        if isinstance(bid, str) and bid in allowed_bids and bid not in predicted:
            predicted.append(bid)
    tags: list[str] = []
    for tag in raw.get("issue_tags") or []:
        if tag in ISSUE_TAGS and tag not in tags:
            tags.append(tag)
    if verdict != "insufficient" and not predicted:
        verdict = "insufficient"
        if "evidence_missing_or_incomplete" not in tags:
            tags.append("evidence_missing_or_incomplete")
    try:
        confidence = float(raw.get("confidence", 0.4))
    except (TypeError, ValueError):
        confidence = 0.4
    confidence = max(0.0, min(1.0, confidence))
    rationale = str(raw.get("rationale_short") or "").strip()
    if not rationale:
        rationale = "The model did not return a rationale."
    return {
        "instance_id": instance_id,
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "predicted_eids": predicted,
        "issue_tags": tags,
        "rationale_short": rationale,
    }


def format_blocks(blocks: list[dict]) -> str:
    parts = []
    for block in blocks:
        section = block.get("section") or ""
        page = block.get("page")
        place = f"{section}, page {page}".strip(", ")
        parts.append(f"[{block['bid']}] ({place})\n{block['text']}")
    return "\n\n".join(parts)
