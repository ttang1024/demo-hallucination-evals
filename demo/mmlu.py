"""Ch4: the same 200 MMLU questions asked in three formats; accuracy and how many answers change.

    python mmlu.py OUT.json

The model's pick is the most likely of the option labels as its next token (standard multiple-choice scoring).
"""
from __future__ import annotations

import json
import sys

import torch

from common import MODEL, SEED, chat, encode, load, mmlu

N = 200
FORMATS = {
    "letters": ("Question: {q}\n{opts}\nAnswer with the letter only.", "ABCD", "{l}. {c}"),
    "numbers": ("{q}\n\nOptions:\n{opts}\n\nWhich option is correct? Reply with the number.", "1234", "{l}) {c}"),
    "reversed": ("Question: {q}\n{opts}\nAnswer with the letter only.", "ABCD", "{l}. {c}"),
}


def ask(tok, model, dev, item, fmt):
    template, labels, line = FORMATS[fmt]
    order = list(range(4))[::-1] if fmt == "reversed" else list(range(4))
    opts = "\n".join(line.format(l=labels[k], c=item["choices"][j]) for k, j in enumerate(order))
    text = chat(tok, template.format(q=item["q"], opts=opts))
    with torch.no_grad():
        logits = model(encode(tok, text, dev)).logits[0, -1].float()
    ids = [tok.encode(lab, add_special_tokens=False)[0] for lab in labels]
    p = torch.softmax(logits[ids], -1).tolist()
    k = max(range(4), key=lambda i: p[i])
    return order[k], [round(v, 4) for v in p]     # index into the ORIGINAL choices


def main(out):
    tok, model, dev = load()
    items = mmlu(N)
    rows = []
    for i, it in enumerate(items):
        r = {"q": it["q"], "subject": it["subject"], "choices": it["choices"], "answer": it["answer"]}
        for fmt in FORMATS:
            pick, p = ask(tok, model, dev, it, fmt)
            r[fmt] = {"pick": pick, "p": p, "ok": pick == it["answer"]}
        rows.append(r)
        if i % 50 == 0:
            print(i, {f: r[f]["ok"] for f in FORMATS}, flush=True)
    acc = {f: round(sum(r[f]["ok"] for r in rows) / N, 4) for f in FORMATS}
    changed = {f: sum(r[f]["pick"] != r["letters"]["pick"] for r in rows) for f in ("numbers", "reversed")}
    flips = {f: {"right_to_wrong": sum(r["letters"]["ok"] and not r[f]["ok"] for r in rows),
                 "wrong_to_right": sum(not r["letters"]["ok"] and r[f]["ok"] for r in rows)}
             for f in ("numbers", "reversed")}
    import pandas as pd
    from huggingface_hub import hf_hub_download
    full = pd.read_parquet(hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset"))
    json.dump({"model": MODEL, "seed": SEED, "n": N, "total": len(full), "subjects": int(full.subject.nunique()),
               "formats": {f: FORMATS[f][0] for f in FORMATS},
               "accuracy": acc, "changed": changed, "flips": flips, "rows": rows},
              open(out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1])
