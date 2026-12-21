# demo-hallucination-evals

Code for the video **"Why AI Makes Things Up (and How We Measure It)"** on [A Bit Wiser](https://www.youtube.com/@ABitWiserDev).

We asked a real AI model about a physicist we made up. It wrote him a confident biography. In this animated explainer we find out why: language models write likely text, and when the knowledge is missing, likely text is a guess that sounds just as sure. Then we measure it on a laptop: how well the model's hidden confidence matches reality, why most tests reward guessing, how benchmarks like MMLU can mislead, and how an AI judge can be fooled by answer order and confident filler. Finally: what actually helps.

## Run

Python 3.10+. From the repository root:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd demo && python <file>.py
```

| file | what it is |
|---|---|
| `demo/calib.py` | Ch2/Ch3/Ch6: answer 400 TriviaQA questions; confidence = the probability the model gave its own answer. |
| `demo/common.py` | Shared helpers: the small instruct model, chat prompts, datasets, answer normalisation. |
| `demo/judge.py` | Ch5: the same small model as a judge. Two answers to a trivia question, one right (TriviaQA's answer), one |
| `demo/mmlu.py` | Ch4: the same 200 MMLU questions asked in three formats; accuracy and how many answers change. |
| `demo/probs.py` | Hook + Ch1: what the model says about a made-up person, and its next-token probabilities for a famous, |
| `demo/scoring.py` | Scoring rules and calibration maths (pure Python, no model): used by the captures and the tests. |

Results are measured on one machine; your numbers will differ.
