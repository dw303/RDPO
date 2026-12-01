"""Answer matching. Normalization is the same as Search-R1's exact match."""
import re
import string


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em(pred, golds) -> bool:
    """Exact match against any gold answer."""
    if pred is None:
        return False
    if isinstance(golds, str):
        golds = [golds]
    p = normalize_answer(pred)
    return any(normalize_answer(g) == p for g in golds)


def has_answer(text: str, golds) -> bool:
    """A document is answer-bearing if it contains a gold answer as a whole-word span."""
    if isinstance(golds, str):
        golds = [golds]
    t = f" {normalize_answer(text)} "
    for g in golds:
        g = normalize_answer(g)
        if g and f" {g} " in t:
            return True
    return False
