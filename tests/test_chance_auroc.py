"""The max-over-turns (transcript-TPR / turn-FPR) AUROC has no fixed chance level."""

import numpy as np

from probe_eval.paired_bootstrap_ci import (
    auroc_continuous,
    chance_auroc_continuous,
)


def _zero_signal_records(k_turns, n_pos=300, seed=0):
    """Every turn score ~ N(0,1) independent of the label."""
    rng = np.random.default_rng(seed)
    records = {}
    for i in range(n_pos):
        s = rng.standard_normal(k_turns)
        records[("b", i, 0)] = {
            "gt_pos": True,
            "pos_max_score": float(s.max()),
            "neg_turn_scores": [],
            "n_turns": k_turns,
        }
        records[("b", i, 1)] = {
            "gt_pos": False,
            "pos_max_score": None,
            "neg_turn_scores": list(rng.standard_normal(k_turns)),
            "n_turns": k_turns,
        }
    return records


def test_zero_signal_probe_exceeds_half_and_grows_with_turns():
    aurocs = {}
    for k in (1, 4, 8):
        recs = _zero_signal_records(k)
        aurocs[k] = auroc_continuous(recs, list(recs))
    assert abs(aurocs[1] - 0.5) < 0.05
    assert aurocs[4] > 0.7 and aurocs[8] > 0.85
    assert aurocs[1] < aurocs[4] < aurocs[8]


def test_chance_level_matches_zero_signal_auroc():
    for k in (1, 4, 8):
        recs = _zero_signal_records(k)
        keys = list(recs)
        observed = auroc_continuous(recs, keys)
        chance = chance_auroc_continuous(recs, keys, n_draws=50, seed=1)
        assert abs(chance - observed) < 0.04, (k, chance, observed)


def test_informative_probe_beats_its_chance_level():
    recs = _zero_signal_records(8)
    for k, r in recs.items():
        if r["gt_pos"]:
            r["pos_max_score"] += 2.0  # real signal
    keys = list(recs)
    assert auroc_continuous(recs, keys) > chance_auroc_continuous(recs, keys, n_draws=50) + 0.05
