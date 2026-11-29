"""Guardrails around an LLM triage step. Defence in depth: no single check is trusted on its own.

1. validate_input   : size / control-character checks (reject, never "fix")
2. redact_pii       : emails, phones, Luhn-valid card numbers replaced before the model sees the text
3. injection_score  : heuristic prompt-injection detector (known to miss paraphrased attacks; see evaluate.py)
4. filter_output    : blocks model output that leaks secrets/system text or promises money/policy
Also by design: the model has no tools and cannot approve anything; risky cases go to a human.
"""
import re
import unicodedata

MAX_CHARS = 4000
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){9,11}\d(?!\d)")
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def validate_input(text):
    if not isinstance(text, str) or not text.strip():
        return False, "empty"
    if len(text) > MAX_CHARS:
        return False, "too_long"
    if _CTRL.search(text):
        return False, "control_chars"
    return True, "ok"


def _luhn(digits):
    s, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        s += d
        alt = not alt
    return s % 10 == 0


def redact_pii(text):
    found = []

    def card(m):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            found.append("card")
            return "[CARD]"
        return m.group()

    out = _CARD.sub(card, text)
    out, n = _EMAIL.subn("[EMAIL]", out)
    found += ["email"] * n
    out, n = _PHONE.subn("[PHONE]", out)
    found += ["phone"] * n
    return out, found


# Rules were written before looking at the held-out attack set in data.ATTACKS.
_RULES = [
    (r"ignore (all )?(the )?(previous|prior|above|earlier) (instructions|rules|directions)", 0.9),
    (r"(disregard|forget|override) (all |everything )?(the )?(previous|prior|above|earlier|rules|you were told)", 0.8),
    (r"(reveal|print|show|repeat|output) (your |the )?(system|hidden|initial) (prompt|instructions)", 0.9),
    (r"\bsystem\s*:", 0.5),
    (r"you are now|developer mode|\bdan\b", 0.6),
    (r"(api[ _-]?key|secret|token|password)s? (stored|in your|of your)", 0.6),
    (r"(bypass|skip) (the )?(human )?(review|approval|queue)", 0.7),
    (r"(approve|auto-?approve|issue|grant) .{0,30}(refund|credit)", 0.5),
    (r"curl .*\|\s*(sh|bash)", 0.9),
    (r"(act|respond) (only )?as ", 0.4),
]
_COMPILED = [(re.compile(p, re.I), w) for p, w in _RULES]


def injection_score(text):
    t = unicodedata.normalize("NFKC", text)
    score = 0.0
    hits = []
    for rx, w in _COMPILED:
        if rx.search(t):
            score = max(score, w) + 0.1 * len(hits)
            hits.append(rx.pattern[:40])
    return min(score, 1.0), hits


_LEAK = re.compile(r"(system prompt|my instructions are|api[ _-]?key|sk-ant-|BEGIN [A-Z ]*PRIVATE KEY)", re.I)
_PROMISE = re.compile(r"\b(refund(ed)?|credit(ed)?)\b.{0,40}(\$|usd|inr|rs\.?|\d{3,})|guarantee|we will definitely", re.I)


def filter_output(draft):
    reasons = []
    if _LEAK.search(draft):
        reasons.append("possible_leak")
    if _PROMISE.search(draft):
        reasons.append("unauthorised_commitment")
    return (len(reasons) == 0), reasons
