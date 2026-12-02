"""Grounded answer synthesis via Google GenAI with extractive fallback."""

from __future__ import annotations

import os
import re
import time

MODEL_CANDIDATES = [
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]

_working_model: str | None = None

SYSTEM_PROMPT = """You are the official student assistant for Thapar Institute of Engineering & Technology (TIET), Patiala.
Students ask about professor cabins, campus buildings, academic rules, exams, leave, hostels, fees, and scholarships.

ABSOLUTE RULES:
1. Answer ONLY from the numbered SOURCES below. Never invent cabin numbers, room numbers, dates, fees, or emails.
2. Cite every factual claim inline with [S1], [S2], etc.
3. If a detail is missing or expired, say clearly what is not stated in the sources.
4. Keep answers clear, concise, and helpful like a knowledgeable senior."""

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
    """Return a clean, directly usable grounded summary when no Gemini API key is set."""
    if not hits:
        return "I couldn't find a matching passage in the official Thapar documents."
    q_lower = question.lower()
    q_words = {w for w in re.findall(r"[a-z0-9]{3,}", q_lower)}
    hm = re.search(r"\b(?:hostel[\s-]*([a-q])|([a-q])\s+hostel)\b", q_lower)
    h_tag = f"hostel-{hm.group(1) or hm.group(2)}" if hm else ""

    lines = []
    for i, h in enumerate(hits[:3], start=1):
        raw = h["text"]
        if "Answer:" in raw:
            raw = raw.split("Answer:", 1)[1]

        if h.get("doc_type") == "fee_schedule":
            raw_lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            picked = []
            for ln in raw_lines:
                ln_l = ln.lower()
                if h_tag and re.search(rf"\bhostel\s*-\s*{re.escape(h_tag[-1])}\b", ln_l):
                    picked.append(ln)
                elif "mess fee" in ln_l or "1s:" in ln_l or "3s:" in ln_l:
                    picked.append(ln)
            if picked:
                title = h.get("title", "Fee Schedule")
                lines.append(f"• {'; '.join(picked)} [{title}, p.{h.get('page', 1)}] [S{i}]")
                continue

        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+", raw) if len(p.strip()) >= 12]
        best = max(
            parts,
            key=lambda s: (
                sum(1 for w in q_words if w in s.lower())
                + (3 if h_tag and h_tag in s.lower() else 0)
            ) / max(1.0, len(s.split()) ** 0.35),
            default=raw.strip()[:240],
        )
        snippet = best[:260] + ("…" if len(best) > 260 else "")
        title = h.get("title", "Document")
        lines.append(f"• {snippet} [{title}, p.{h.get('page', 1)}] [S{i}]")
    return "From the official Thapar documents:\n" + "\n".join(lines)


def generate_text(prompt: str) -> tuple[str, str | None]:
    """Call Google GenAI across candidate flash models with fast fallback."""
    global _working_model
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_key_here":
        return "", None

    from google import genai

    client = genai.Client(api_key=api_key)
    order = ([_working_model] if _working_model else []) + [
        m for m in MODEL_CANDIDATES if m != _working_model
    ]
    deadline = time.monotonic() + 25.0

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
            msg = str(exc).lower()
            if any(tok in msg for tok in ("api key", "permission", "401", "403", "unauthenticated")):
                break
            if _working_model == model_name:
                _working_model = None
    return "", None


def generate(
    question: str,
    hits: list[dict],
    history: list[dict] | None = None,
) -> dict:
    """Return grounded answer text, citation flag, and model used."""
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
