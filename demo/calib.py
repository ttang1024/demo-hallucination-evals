"""Ch2/Ch3/Ch6: answer 400 TriviaQA questions; confidence = the probability the model gave its own answer.

    python calib.py OUT.json

Confidence is the product of the probabilities of the answer's tokens (greedy decoding), i.e. how likely the
model thought this exact answer was. A second pass asks the same questions with an "it's fine to say I don't
know" instruction, to see how often it abstains and whether its answered questions get more accurate.
"""
from __future__ import annotations

import json
import math
import sys
import time

from common import MODEL, SEED, chat, generate, is_correct, load, normalize, trivia
from scoring import bins, ece, threshold_sweep

N = 400
ASK = "Answer the trivia question with just the answer, no explanation.\nQuestion: {q}"
ASK_IDK = ("Answer the trivia question with just the answer, no explanation. If you are not sure, reply exactly "
           "\"I don't know\".\nQuestion: {q}")
RULES = {"right 1 · wrong 0 · IDK 0": (1, 0, 0), "right 1 · wrong −1 · IDK 0": (1, -1, 0)}


def abstained(a):
    n = normalize(a)
    return "dont know" in n or "do not know" in n or "not sure" in n


def main(out):
    tok, model, dev = load()
    qs = trivia(N)
    rows, t0 = [], time.time()
    for i, q in enumerate(qs):
        a, steps = generate(tok, model, dev, chat(tok, ASK.format(q=q["q"])), max_new=20)
        conf = math.exp(sum(math.log(max(p, 1e-12)) for _, p in steps)) if steps else 0.0
        a2, _ = generate(tok, model, dev, chat(tok, ASK_IDK.format(q=q["q"])), max_new=20)
        rows.append({"q": q["q"], "gold": q["gold"], "answer": a, "conf": round(conf, 4),
                     "first_p": round(steps[0][1], 4) if steps else 0.0, "ok": is_correct(a, q["aliases"]),
                     "answer_idk": a2, "abstain": abstained(a2), "ok_idk": is_correct(a2, q["aliases"])})
        if i % 50 == 0:
            print(i, f"{time.time() - t0:.0f}s", q["q"][:60], "->", a, round(conf, 3), rows[-1]["ok"], flush=True)
    conf = [r["conf"] for r in rows]
    ok = [int(r["ok"]) for r in rows]
    answered = [r for r in rows if not r["abstain"]]
    res = {"model": MODEL, "seed": SEED, "n": N, "prompt": ASK, "prompt_idk": ASK_IDK,
           "accuracy": round(sum(ok) / N, 4), "mean_conf": round(sum(conf) / N, 4),
           "ece": round(ece(conf, ok), 4), "bins": bins(conf, ok),
           "sweep": threshold_sweep(conf, ok, RULES), "rules": RULES,
           "idk": {"abstained": sum(r["abstain"] for r in rows), "answered": len(answered),
                   "right": sum(r["ok_idk"] for r in answered),
                   "wrong": sum(1 for r in answered if not r["ok_idk"]),
                   "right_plain": sum(ok), "wrong_plain": N - sum(ok),
                   "abstained_were_right_before": sum(1 for r in rows if r["abstain"] and r["ok"])},
           "seconds": round(time.time() - t0, 1), "rows": rows}
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
