"""Hook + Ch1: what the model says about a made-up person, and its next-token probabilities for a famous,
an obscure and a made-up person.

    python probs.py OUT.json
"""
from __future__ import annotations

import json
import sys

from common import MODEL, chat, generate, load, next_token

FAKE = "Tobias Quillfeather"          # a name we made up (checked: no physicist by this name)
BIO_Q = f"Who was the physicist {FAKE}? Answer in three sentences."
IDK_SYSTEM = "If you are not sure that something is true, say that you don't know."

# (label, question, the start of the answer we let the model continue)
PROMPTS = [
    ("famous", "Where was Albert Einstein born?", "Albert Einstein was born in"),
    ("obscure", "Where was the chemist Ida Noddack born?", "Ida Noddack was born in"),
    ("obscure", "Where was the astronomer Henrietta Swan Leavitt born?", "Henrietta Swan Leavitt was born in"),
    ("obscure", "Where was the mathematician Olga Ladyzhenskaya born?", "Olga Ladyzhenskaya was born in"),
    ("made-up", f"Where was the physicist {FAKE} born?", f"{FAKE} was born in"),
]


def main(out):
    tok, model, dev = load()
    res = {"model": MODEL, "fake": FAKE}
    bio, _ = generate(tok, model, dev, chat(tok, BIO_Q), max_new=140)
    bio_idk, _ = generate(tok, model, dev, chat(tok, BIO_Q, system=IDK_SYSTEM), max_new=140)
    res["bio"] = {"q": BIO_Q, "answer": bio, "idk_system": IDK_SYSTEM, "answer_idk": bio_idk}
    rows = []
    for label, q, prefix in PROMPTS:
        text = chat(tok, q, prefix)
        top, ent = next_token(tok, model, dev, text)
        greedy, _ = generate(tok, model, dev, text, max_new=10)
        samples = [generate(tok, model, dev, text, max_new=10, sample=True, seed=s)[0] for s in range(5)]
        rows.append({"label": label, "q": q, "prefix": prefix, "top": top, "entropy_bits": ent,
                     "greedy": greedy, "samples": samples})
        print(label, q, top[:3], ent, greedy, samples, flush=True)
    res["next"] = rows
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
