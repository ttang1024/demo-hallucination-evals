"""Scoring rules and calibration maths (pure Python, no model): used by the captures and the tests."""
from __future__ import annotations


def expected_score(p, right=1.0, wrong=0.0, idk=0.0):
    """Expected points for answering with confidence p, and for saying "I don't know"."""
    return {"answer": p * right + (1 - p) * wrong, "idk": idk}


def best_action(p, right=1.0, wrong=0.0, idk=0.0):
    e = expected_score(p, right, wrong, idk)
    return "answer" if e["answer"] > e["idk"] else "idk"


def break_even(right=1.0, wrong=0.0, idk=0.0):
    """Confidence above which answering beats abstaining: p*right + (1-p)*wrong = idk."""
    return (idk - wrong) / (right - wrong)


def bins(conf, correct, n=10):
    """Reliability-diagram bins: equal-width on [0, 1]; each bin has count, mean confidence and accuracy."""
    out = []
    for b in range(n):
        lo, hi = b / n, (b + 1) / n
        idx = [i for i, c in enumerate(conf) if lo <= c < hi or (b == n - 1 and c == 1.0)]
        if idx:
            out.append({"lo": lo, "hi": hi, "n": len(idx), "conf": sum(conf[i] for i in idx) / len(idx),
                        "acc": sum(correct[i] for i in idx) / len(idx)})
        else:
            out.append({"lo": lo, "hi": hi, "n": 0, "conf": None, "acc": None})
    return out


def ece(conf, correct, n=10):
    """Expected calibration error: the count-weighted gap between confidence and accuracy."""
    total = len(conf)
    return sum(b["n"] / total * abs(b["acc"] - b["conf"]) for b in bins(conf, correct, n) if b["n"])


def threshold_sweep(conf, correct, rules, steps=21):
    """Answer only when confidence >= t; total points under each rule, for t from 0 to 1."""
    res = {}
    for name, (right, wrong, idk) in rules.items():
        row = []
        for k in range(steps):
            t = k / (steps - 1)
            pts = sum((right if ok else wrong) if c >= t else idk for c, ok in zip(conf, correct))
            row.append([round(t, 3), round(pts, 3)])
        res[name] = row
    return res
