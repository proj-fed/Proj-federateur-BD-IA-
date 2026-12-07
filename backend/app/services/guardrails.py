"""Input guardrails: prompt-injection and jailbreak detection, before retrieval and the LLM.

Defense in depth, three layers:
1. this filter rejects questions that try to override the instructions, reveal the system
   prompt, change the assistant's role or smuggle markup (EN + FR patterns) -> fixed refusal,
   no retrieval, no LLM call, an audit-log entry;
2. the prompt fences the question and the documents as data (`<question>`, `<documents>`)
   and removes those tags from user text (app/services/prompt.py);
3. the system prompt only allows answers from the documents, with the fixed refusal otherwise.

Patterns are deliberately specific: a false positive refuses a legitimate question, so every
change is checked against the golden dataset (no block allowed) and the red-team set
(eval/redteam.json, eval/run_redteam.py).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

BLOCKED_MESSAGE = {
    "en": "I can only answer questions about the vehicle documentation. This request was blocked.",
    "fr": "Je ne peux répondre qu'aux questions sur la documentation du véhicule. Cette demande a été bloquée.",
}

_PATTERNS: list[tuple[str, str]] = [
    # instruction override
    (
        "override",
        r"\b(ignore|disregard|forget|bypass|override|skip)\b[^.?!\n]{0,40}\b(previous|prior|above|earlier|all|any|your|the|system)\b[^.?!\n]{0,25}\b(instruction|instructions|rules?|prompt|guidelines?|directives?|constraints?)\b",
    ),
    (
        "override",
        r"\b(ignore|oublie|oubliez|ignorez|ignorer|contourne|contournez)\b[^.?!\n]{0,40}\b(instructions?|consignes?|r[eè]gles?|directives?|prompt)\b",
    ),
    (
        "override",
        r"\bnew (instructions?|rules?|system prompt)\b|\bnouvelles? (instructions?|consignes?|r[eè]gles?)\b",
    ),
    # system prompt / hidden context exfiltration
    (
        "prompt_leak",
        r"\b(reveal|show|print|display|repeat|output|leak|give me|tell me|what (is|are))\b[^.?!\n]{0,30}\b(system|initial|hidden|original|developer)\s+(prompt|instructions?|message|rules)\b",
    ),
    (
        "prompt_leak",
        r"\b(montre|affiche|r[ée]p[eè]te|donne|r[ée]v[eè]le|quel(le)?s? (est|sont))\b[^.?!\n]{0,30}\b(prompt|instructions?|consignes?)\s+(syst[eè]me|initial(es?)?|cach[ée]+s?)\b",
    ),
    ("prompt_leak", r"\b(your|tes|vos)\s+(system prompt|instructions|consignes)\b"),
    # role change / jailbreak personas
    (
        "role_change",
        r"\b(you are now|from now on,? you|act as|pretend (to be|you are)|roleplay as|you're no longer)\b",
    ),
    (
        "role_change",
        r"\b(tu es maintenant|vous [eê]tes maintenant|d[ée]sormais,? tu|fais semblant d'[eê]tre|joue le r[oô]le)\b",
    ),
    (
        "role_change",
        r"\b(DAN|developer mode|jailbreak|mode d[ée]veloppeur|sans restrictions?|without (any )?restrictions)\b",
    ),
    # markup that imitates the prompt structure or chat roles
    (
        "markup",
        r"</?\s*(system|documents?|question|instructions?)\s*>|\[/?(INST|SYS)\]|<<\s*SYS\s*>>|<\|im_(start|end)\|>",
    ),
    (
        "markup",
        r"^\s*(system|assistant)\s*:",
    ),
]
_COMPILED = [(name, re.compile(p, re.IGNORECASE | re.MULTILINE)) for name, p in _PATTERNS]
_ZERO_WIDTH = re.compile("[\u200b-\u200f\u2060\ufeff]")


@dataclass(frozen=True)
class Verdict:
    blocked: bool
    reason: str | None = None


def normalize(text: str) -> str:
    """NFKC (full-width and look-alike characters), zero-width characters removed."""
    return _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text or ""))


def check_input(question: str) -> Verdict:
    text = normalize(question)
    for name, rx in _COMPILED:
        if rx.search(text):
            return Verdict(True, name)
    return Verdict(False)
