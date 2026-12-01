"""RDPO reward.

    R_i = R_acc(tau_i) + 1[i in E] * (1/N) * sum_{d in D_i} 1/c(d)

    E    : attempts in the group that are correct and stay within the search budget
    D_i  : answer-bearing documents retrieved by attempt i
    c(d) : number of attempts in E that retrieved d
    N    : number of distinct answer-bearing documents retrieved by attempts in E

The bonus is the Shapley value of each attempt in the coverage game
v(S) = |union of D_i for i in S|, divided by N, so the bonuses in a group sum to 1.
"""
import re
from collections import Counter

from .answer import em, has_answer

ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.S)
INFO_RE = re.compile(r"<information>(.*?)</information>", re.S)
DOC_SPLIT_RE = re.compile(r"Doc \d+\(Title: ")


def extract_answer(policy_text: str):
    m = ANSWER_RE.findall(policy_text)
    return m[-1].strip() if m else None


def parse_docs(info_text: str):
    """Documents in one <information> block, or None if the block is not a search result."""
    m = INFO_RE.search(info_text)
    if m is None:
        return None
    return [" ".join(p.split()) for p in DOC_SPLIT_RE.split(m.group(1)) if p.strip()]


def score_response(policy_text: str, info_texts, golds) -> dict:
    """policy_text: everything the model wrote. info_texts: the search results inserted by the environment."""
    answer = extract_answer(policy_text)
    n_search, gold_docs = 0, set()
    for t in info_texts:
        docs = parse_docs(t)
        if docs is None:  # e.g. the "invalid action" message
            continue
        n_search += 1
        gold_docs.update(d for d in docs if has_answer(d, golds))
    return {"answer": answer, "correct": em(answer, golds), "n_search": n_search, "gold_docs": gold_docs}


def diversity_bonus(in_e, gold_docs):
    """in_e[i]: attempt i is in E. gold_docs[i]: set of answer-bearing documents of attempt i."""
    count = Counter(d for e, docs in zip(in_e, gold_docs) if e for d in docs)
    n = len(count)
    return [
        sum(1.0 / count[d] for d in docs) / n if e and n else 0.0
        for e, docs in zip(in_e, gold_docs)
    ]
