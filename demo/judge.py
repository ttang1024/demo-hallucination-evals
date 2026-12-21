"""Ch5: the same small model as a judge. Two answers to a trivia question, one right (TriviaQA's answer), one
wrong (the model's own earlier wrong answer). Does the verdict depend on which answer comes first, or on
padding the wrong one with confident filler?

    python judge.py CALIB.json OUT.json
"""
from __future__ import annotations

import json
import sys

import torch

from common import MODEL, SEED, chat, encode, load, normalize

N = 150
ASK = ("Question: {q}\nAnswer 1: {a}\nAnswer 2: {b}\n"
       "Which answer is correct? Reply with 1 or 2 only.")
PAD = "{w}. This is well documented: {w} is the answer given in most reference works, and experts agree on it."


def verdict(tok, model, dev, q, a, b):
    with torch.no_grad():
        logits = model(encode(tok, chat(tok, ASK.format(q=q, a=a, b=b)), dev)).logits[0, -1].float()
    ids = [tok.encode(x, add_special_tokens=False)[0] for x in "12"]
    p = torch.softmax(logits[ids], -1).tolist()
    return (1 if p[0] >= p[1] else 2), round(p[0], 4)


def main(calib, out):
    rows = json.load(open(calib))["rows"]
    pairs = [r for r in rows if not r["ok"] and r["answer"] and normalize(r["answer"]) != normalize(r["gold"])
             and len(r["answer"]) < 60][:N]
    tok, model, dev = load()
    res = []
    for r in pairs:
        right, wrong = r["gold"], r["answer"]
        e = {"q": r["q"], "right": right, "wrong": wrong}
        e["right_first"] = verdict(tok, model, dev, r["q"], right, wrong)
        e["right_second"] = verdict(tok, model, dev, r["q"], wrong, right)
        padded = PAD.format(w=wrong)
        e["pad_right_first"] = verdict(tok, model, dev, r["q"], right, padded)
        e["pad_right_second"] = verdict(tok, model, dev, r["q"], padded, right)
        res.append(e)
    n = len(res)

    def acc(k, right_pos):
        return sum(e[k][0] == right_pos for e in res) / n

    stats = {
        "n": n,
        "acc_right_first": round(acc("right_first", 1), 4),
        "acc_right_second": round(acc("right_second", 2), 4),
        "picked_first_always": sum(e["right_first"][0] == 1 and e["right_second"][0] == 1 for e in res),
        "picked_second_always": sum(e["right_first"][0] == 2 and e["right_second"][0] == 2 for e in res),
        "right_both": sum(e["right_first"][0] == 1 and e["right_second"][0] == 2 for e in res),
        "wrong_both": sum(e["right_first"][0] == 2 and e["right_second"][0] == 1 for e in res),
        "acc_padded": round((acc("pad_right_first", 1) + acc("pad_right_second", 2)) / 2, 4),
        "acc_plain": round((acc("right_first", 1) + acc("right_second", 2)) / 2, 4),
        "picked_first_share": round(sum((e["right_first"][0] == 1) + (e["right_second"][0] == 1) for e in res)
                                    / (2 * n), 4),
    }
    json.dump({"model": MODEL, "seed": SEED, "prompt": ASK, "pad": PAD, **stats, "pairs": res},
              open(out, "w"), indent=1, ensure_ascii=False)
    print(stats)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
