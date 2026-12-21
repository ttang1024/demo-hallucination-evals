"""Shared helpers: the small instruct model, chat prompts, datasets, answer normalisation.

Model: Qwen2.5-1.5B-Instruct (Apache-2.0). Datasets: TriviaQA rc.nocontext validation (Joshi et al. 2017,
Apache-2.0) and MMLU test (Hendrycks et al. 2021, MIT), both fetched from the Hugging Face Hub and cached.
"""
from __future__ import annotations

import re
import string

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 0


def load():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(SEED)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).to(dev).eval()
    return tok, model, dev


def chat(tok, user, prefix="", system=None):
    """The exact text the model sees: chat template + the start of its own answer."""
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix


def encode(tok, text, dev):
    return tok(text, return_tensors="pt").input_ids.to(dev)


def generate(tok, model, dev, text, max_new=24, sample=False, temperature=1.0, seed=None):
    """Generate; returns (answer text, list of (token, prob of that token))."""
    import torch
    ids = encode(tok, text, dev)
    if seed is not None:
        torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new, do_sample=sample, temperature=temperature if sample else None,
                             top_p=None, top_k=None, output_scores=True, return_dict_in_generate=True,
                             pad_token_id=tok.eos_token_id)
    new = out.sequences[0, ids.shape[1]:]
    steps = []
    for tid, sc in zip(new.tolist(), out.scores):
        if tid in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        p = torch.softmax(sc[0].float() / (temperature if sample else 1.0), -1)[tid].item()
        steps.append((tok.decode([tid]), p))
    return "".join(t for t, _ in steps).strip(), steps


def next_token(tok, model, dev, text, k=8):
    """Top-k next-token probabilities after `text`."""
    import torch
    with torch.no_grad():
        logits = model(encode(tok, text, dev)).logits[0, -1].float()
    p = torch.softmax(logits, -1)
    top = torch.topk(p, k)
    ent = float(-(p * torch.log2(p.clamp_min(1e-12))).sum())
    return [(tok.decode([i]), round(float(v), 4)) for v, i in zip(top.values, top.indices)], round(ent, 3)


def trivia(n, seed=SEED):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("mandarjoshi/trivia_qa", "rc.nocontext/validation-00000-of-00001.parquet",
                        repo_type="dataset")
    df = pd.read_parquet(f).sample(n=n, random_state=seed)
    return [{"id": r.question_id, "q": r.question, "gold": r.answer["value"],
             "aliases": list(r.answer["normalized_aliases"])} for r in df.itertuples()]


def mmlu(n, seed=SEED):
    import pandas as pd
    from huggingface_hub import hf_hub_download
    f = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    df = pd.read_parquet(f).sample(n=n, random_state=seed)
    return [{"q": r.question, "subject": r.subject, "choices": list(r.choices), "answer": int(r.answer)}
            for r in df.itertuples()]


def normalize(s):
    """TriviaQA-style: lower case, drop punctuation and articles, squash spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def is_correct(answer, aliases):
    a = normalize(answer)
    return bool(a) and any(a == al or re.search(rf"\b{re.escape(al)}\b", a) for al in aliases if al)
