"""Intent classification across 15 campus/academic categories including faculty cabins."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EXAMPLES: dict[str, list[str]] = {
    "FACULTY_CABIN": [
        "where is professor cabin",
        "find Dr faculty office room number",
        "which block and floor is professor sitting in",
        "faculty cabin location and email",
    ],
    "ELECTIVES": [
        "how do I choose my elective",
        "can I change my elective now",
        "which open electives are offered",
        "elective eligibility and prerequisites",
    ],
    "COURSE_REGISTRATION": [
        "how do I register for courses",
        "add drop deadline",
        "how many credits do I need this semester",
        "course registration portal steps",
    ],
    "EXAMINATIONS": [
        "when is the mid semester exam",
        "how do I apply for re-evaluation",
        "supplementary exam procedure",
        "what happens if I have a backlog",
    ],
    "ATTENDANCE": [
        "what is the minimum attendance requirement",
        "I am short on attendance",
        "does medical leave count towards attendance",
        "attendance detained rules",
    ],
    "LEAVE": [
        "how do I apply for leave",
        "I need to go home for four days what do I do",
        "medical leave procedure",
        "who approves my leave application",
    ],
    "FEES": [
        "how do I pay my fees",
        "fee payment deadline and late fine",
        "fee refund policy",
        "how do I get a fee receipt",
    ],
    "HOSTEL": [
        "hostel room allotment process",
        "hostel night out and late entry rules",
        "how do I change my hostel room",
        "hostel timings and retention notice",
    ],
    "SCHOLARSHIP": [
        "how do I apply for a scholarship",
        "merit scholarship eligibility",
        "financial aid for students",
        "scholarship deadline",
    ],
    "ADMINISTRATION": [
        "how do I get a bonafide certificate",
        "I lost my ID card",
        "how do I request an official transcript",
        "where do I submit this form",
    ],
    "ACADEMICS": [
        "what is the CGPA calculation",
        "branch change rules",
        "minor degree requirements",
        "academic regulations for my batch",
        "what courses are in the curriculum",
        "course scheme for my branch",
    ],
    "CLUBS": [
        "how do I join a club",
        "which societies are recruiting",
        "how do I book a venue for an event",
        "student chapter activities",
    ],
    "PLACEMENTS": [
        "placement eligibility criteria",
        "internship registration process",
        "how does the placement cell work",
        "cgpa cutoff for companies",
    ],
    "CAMPUS": [
        "where is the library or food court",
        "where is TAN complex or LT building",
        "what facilities are on campus",
        "how do I get to the auditorium or COS complex",
    ],
}

KEYWORDS: list[tuple[str, str]] = [
    (r"\b(?:cabin|office room|which floor|prof\.?|professor|dr\.)\b", "FACULTY_CABIN"),
    (r"\bbonafide\b", "ADMINISTRATION"),
    (r"\btranscript|migration certificate|character certificate|id card\b", "ADMINISTRATION"),
    (r"\belective\b", "ELECTIVES"),
    (r"\battendance|detain|75\s*%", "ATTENDANCE"),
    (r"\bleave\b|\bnight out\b|\bgate pass\b", "LEAVE"),
    (r"\bre-?evaluation|re-?checking|supplementary|backlog|makeup exam|make-up|auxiliary|i-?grade\b", "EXAMINATIONS"),
    (r"\bhostel|mess|warden|retention\b", "HOSTEL"),
    (r"\bscholarship|freeship|financial aid|merit-cum-means\b", "SCHOLARSHIP"),
    (r"\bfee|fees|tuition|refund\b", "FEES"),
    (r"\bplacement|internship|intern|cilp\b", "PLACEMENTS"),
    (r"\badd\s*/?\s*drop|course registration|credits?\b", "COURSE_REGISTRATION"),
]

_CATEGORIES: list[str] = []
_PHRASES: list[str] = []
for cat, phrases in EXAMPLES.items():
    for phrase in phrases:
        _CATEGORIES.append(cat)
        _PHRASES.append(phrase)

_VEC = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), stop_words="english")
_MATRIX = _VEC.fit_transform(_PHRASES)
MIN_CONFIDENCE = 0.24


def classify(question: str) -> tuple[str, float]:
    """Return (intent_category, confidence_0_to_1)."""
    lowered = question.lower()
    for pattern, category in KEYWORDS:
        if re.search(pattern, lowered):
            return category, 1.0

    qv = _VEC.transform([question])
    sims = cosine_similarity(_MATRIX, qv).ravel()
    best_idx = int(sims.argmax())
    best_score = float(sims[best_idx])
    rounded = round(best_score, 3)
    return (_CATEGORIES[best_idx], rounded) if best_score >= MIN_CONFIDENCE else ("GENERAL", rounded)
