"""Grounded answer synthesis via Google GenAI with focused extractive fallback."""

from __future__ import annotations

import os
import re
import time

PER_CALL_TIMEOUT_S = 10
TOTAL_BUDGET_S = 35

MODEL_CANDIDATES = [
    "gemini-flash-lite-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-flash-latest",
]

_working_model: str | None = None

SYSTEM_PROMPT = """You are the official student assistant for Thapar Institute of Engineering & Technology (TIET), Patiala.

ABSOLUTE RULES:
1. Answer ONLY the exact question asked using ONLY the numbered SOURCES below.
2. Do NOT include unrelated background, extra notices, or off-topic details that do not directly answer the student's question.
3. Cite every factual claim inline with its source marker, like [S1].
4. Never invent cabin numbers, room numbers, dates, fee amounts, or emails. If a value is missing from SOURCES, state that clearly in one short sentence."""

_FOLLOWUP_STARTERS = re.compile(
    r"^\s*(?:and\b|also\b|what about\b|how about\b|what if\b|when is\b|when does\b|"
    r"where is\b|where do\b|who\b|is it\b|does it\b|can i\b|can we\b|why\b)",
    re.IGNORECASE,
)
_ANAPHORA_RE = re.compile(
    r"\b(?:it|its|that|this|those|these|they|them|their|same|above|he|she|his|her)\b",
    re.IGNORECASE,
)


def contextualize_query(question: str, history: list[dict] | None) -> str:
    """Attach recent user topic to short or anaphoric follow-ups without an extra LLM call."""
    if not history:
        return question
    prior_users = [
        t["text"].strip()
        for t in history
        if t.get("role") == "user" and (t.get("text") or "").strip()
    ]
    if not prior_users:
        return question

    words = question.split()
    looks_like_followup = (
        bool(_FOLLOWUP_STARTERS.search(question))
        or bool(_ANAPHORA_RE.search(question))
        or len(words) <= 4
    )
    if not looks_like_followup:
        return question

    last_topic = prior_users[-1]
    if last_topic.lower() == question.strip().lower():
        return question
    return f"{last_topic} — {question}"[:400]


def format_history(history: list[dict] | None, max_turns: int = 4) -> str:
    if not history:
        return ""
    lines = []
    for turn in history[-max_turns:]:
        text = (turn.get("text") or "").strip()
        if not text:
            continue
        speaker = "Student" if turn.get("role") == "user" else "Assistant"
        lines.append(f"{speaker}: {text[:300]}")
    return "\n".join(lines)


def build_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        label = h.get("title", "Untitled")
        if h.get("section"):
            label += f" > {h['section']}"
        if h.get("effective_date"):
            label += f" (dated {h['effective_date']})"
        if h.get("expired"):
            label += " [EXPIRED]"
        blocks.append(f"[S{i}] {label}\n{h['text']}")
    return "\n\n".join(blocks)


def _extractive_fallback(question: str, hits: list[dict]) -> str:
    """Return ONLY the directly relevant grounded lines when no Gemini API key is active."""
    if not hits:
        return "I couldn't find a matching passage in the official Thapar documents."

    q_lower = question.lower()
    q_words = {
        w for w in re.findall(r"[a-z0-9]{3,}", q_lower)
        if w not in {"what", "when", "where", "which", "tell", "about", "does", "have", "from", "with", "that", "this"}
    }
    hm = re.search(r"\b(?:hostel[\s-]*([a-q])|([a-q])\s+hostel)\b", q_lower)
    h_letter = (hm.group(1) or hm.group(2)) if hm else ""

    # 1. If a fee_schedule matches a specific hostel or fee query, answer solely from that table.
    if any(w in q_lower for w in ("fee", "fees", "mess", "rent", "tuition")):
        for idx, h in enumerate(hits, start=1):
            if h.get("doc_type") == "fee_schedule":
                raw_lines = [ln.strip() for ln in h["text"].splitlines() if ln.strip()]
                picked = []
                for ln in raw_lines:
                    ln_l = ln.lower()
                    if h_letter and re.search(rf"\bhostel\s*-\s*{re.escape(h_letter)}\b", ln_l):
                        picked.append(ln)
                    elif "mess fee" in ln_l or "1s:" in ln_l or "3s:" in ln_l:
                        picked.append(ln)
                if picked:
                    return "\n".join(picked) + f" [S{idx}]"

    # 2. Otherwise deduplicate by doc_id and pick only the highest-relevance sentence(s).
    seen_docs: set[str] = set()
    candidates: list[tuple[float, str]] = []
    for idx, h in enumerate(hits, start=1):
        doc_key = h.get("doc_id") or h.get("title") or str(idx)
        if doc_key in seen_docs:
            continue
        seen_docs.add(doc_key)

        raw = h["text"]
        if "Answer:" in raw:
            raw = raw.split("Answer:", 1)[1]
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", raw) if len(p.strip()) >= 12]
        if not parts:
            continue

        def _score_part(s: str) -> float:
            s_l = s.lower()
            hits_cnt = sum(1 for w in q_words if w in s_l)
            if h_letter and re.search(rf"\bhostel[\s-]*{re.escape(h_letter)}\b", s_l):
                hits_cnt += 3
            return hits_cnt / max(1.0, len(s.split()) ** 0.35)

        best = max(parts, key=_score_part)
        score = _score_part(best)
        if h.get("doc_type") == "faq":
            score *= 1.35
        snippet = best[:260] + ("…" if len(best) > 260 else "")
        candidates.append((score, f"{snippet} [S{idx}]"))

    if not candidates:
        return "I couldn't find a direct answer in the official Thapar documents."

    candidates.sort(key=lambda item: item[0], reverse=True)
    top_score = candidates[0][0]
    selected = [
        text for sc, text in candidates[:2]
        if sc > 0 and sc >= top_score * 0.65
    ] or [candidates[0][1]]
    return "\n".join(selected)


def _should_try_next_model(exc: Exception) -> bool:
    msg = str(exc).lower()
    if any(k in msg for k in ("api key", "permission", "401", "403", "unauthenticated")):
        return False
    return any(k in msg for k in (
        "not found", "404", "is not supported", "no longer available",
        "deprecated", "429", "quota", "rate limit", "resource_exhausted",
        "503", "504", "deadline exceeded", "timed out", "timeout",
        "overloaded", "unavailable", "high demand",
    ))


def generate_text(prompt: str) -> tuple[str, str | None]:
    """Call Google GenAI across candidate flash models under strict timeout/budget."""
    global _working_model
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_key_here":
        return "", None

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=PER_CALL_TIMEOUT_S * 1000),
    )
    order = ([_working_model] if _working_model else []) + [
        m for m in MODEL_CANDIDATES if m != _working_model
    ]
    deadline = time.monotonic() + TOTAL_BUDGET_S

    for model_name in order:
        if time.monotonic() > deadline:
            break
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt)
            text = (getattr(resp, "text", None) or "").strip()
            if text:
                _working_model = model_name
                return text, model_name
        except Exception as exc:  # noqa: BLE001
            if _working_model == model_name:
                _working_model = None
            if not _should_try_next_model(exc):
                break
    return "", None


def generate(
    question: str,
    hits: list[dict],
    history: list[dict] | None = None,
) -> dict:
    """Return concise, strictly grounded answer text, citation flag, and model used."""
    context = build_context(hits)
    history_block = format_history(history)
    history_section = (
        f"\n\nRECENT CONVERSATION (pronoun context only):\n{history_block}"
        if history_block
        else ""
    )
    prompt = f"{SYSTEM_PROMPT}\n\nSOURCES\n{context}{history_section}\n\nSTUDENT QUESTION: {question}"

    text, model_used = generate_text(prompt)
    if not text:
        return {
            "text": _extractive_fallback(question, hits),
            "grounded": bool(hits),
            "model": None,
        }

    grounded = bool(re.search(r"\[S\d+\]", text))
    if not grounded and hits:
        text += "\n\nNote: Please verify this answer against the cited sources below."
    return {"text": text, "grounded": grounded, "model": model_used}
