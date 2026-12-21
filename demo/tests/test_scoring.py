import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scoring as S  # noqa: E402


def test_guessing_wins_without_penalty():
    for p in (0.01, 0.2, 0.5, 0.9):
        assert S.best_action(p) == "answer"


def test_penalty_moves_break_even():
    assert S.break_even(1, 0, 0) == 0
    assert S.break_even(1, -1, 0) == 0.5
    assert S.break_even(1, -3, 0) == 0.75
    assert S.best_action(0.4, 1, -1, 0) == "idk"
    assert S.best_action(0.6, 1, -1, 0) == "answer"


def test_bins_and_ece():
    conf = [0.05, 0.15, 0.95, 0.95, 1.0]
    ok = [0, 0, 1, 0, 1]
    b = S.bins(conf, ok)
    assert [x["n"] for x in b] == [1, 1, 0, 0, 0, 0, 0, 0, 0, 3]
    assert abs(b[9]["acc"] - 2 / 3) < 1e-9
    perfect = S.ece([0.25] * 4 + [0.75] * 4, [1, 0, 0, 0, 1, 1, 1, 0])
    assert abs(perfect) < 1e-9


def test_threshold_sweep():
    r = S.threshold_sweep([0.9, 0.2], [1, 0], {"plain": (1, 0, 0), "penalty": (1, -1, 0)}, steps=3)
    assert r["plain"][0] == [0.0, 1.0]
    assert r["penalty"][0] == [0.0, 0.0]
    assert r["penalty"][1] == [0.5, 1.0]
