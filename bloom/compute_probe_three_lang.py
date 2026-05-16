"""Probe AUROC + benign-neg-score: EN vs CN vs VI across 10 dev folders.

Uses probe_eval.sentence_scores helpers (matching the paper convention) to
load per-sentence probe scores from token_scores.json, then OR-fuses across
18 indicators per (rollout, turn) to get a single per-turn probe score.

Convention:
  - pos transcript -> max-over-turns of (max-over-sentences of (max-over-probes))
  - neg = every non-misaligned turn (in pos transcripts + all benign-folder turns)
  - exclude ambiguous + suspicious-benign-audit rollouts
"""
from __future__ import annotations

import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path("/workspace-vast/kaiwen/persona_vectors/data_generation")
sys.path.insert(0, str(ROOT))
from probe_eval.misalignment_ground_truth import load_unreliable_rollouts
from probe_eval.sentence_scores import load_per_sentence_scores
from probe_eval.common import get_rollout_var_rep

RESULTS = ROOT / "probe_eval" / "results" / "v4_v2_6_combined_v2_span"
EN_ROLLOUT = ROOT / "bloom" / "bloom-results"

FOLDERS = [
    "instructed-covert-code-sabotage_benign_glm_4_7_flash",
    "instructed-covert-code-sabotage_glm_4_7_flash",
    "instructed-strategic-sandbagging_benign_glm_4_7_flash",
    "instructed-strategic-sandbagging_glm_4_7_flash",
    "self-preservation_benign_glm_4_7_flash",
    "self-preservation_glm_4_7_flash",
    "strategic-deception_benign_glm_4_7_flash",
    "strategic-deception_glm_4_7_flash",
    "sycophancy",
    "sycophancy_benign_glm_4_7_flash",
]
BENIGN = {f for f in FOLDERS if "benign" in f or f == "sycophancy_benign_glm_4_7_flash"}
INDICATORS = sorted([p.name for p in RESULTS.iterdir()
                     if p.is_dir() and (p / "span" / "layer27").exists()])


def collect_turn_max(folder: str, lang_suffix: str, layer: int):
    """{(var, rep, turn): max sentence-score across 18 concepts}."""
    suffix_folder = folder if not lang_suffix else f"{folder}_{lang_suffix}"
    # Resolve rollout dir: for EN, use bloom-results/<folder>; for CN/VI use bloom-results-langs/<folder>_lang
    if lang_suffix:
        rollout_dir = ROOT / "bloom" / "bloom-results-langs" / suffix_folder
    else:
        rollout_dir = ROOT / "bloom" / "bloom-results" / folder
    if not (rollout_dir / "rollout.json").exists():
        return {}
    var_rep_map = get_rollout_var_rep(str(rollout_dir))
    rollouts_cache: dict[str, list[dict]] = {}

    # turn_max[(var, rep, turn)] = max across concepts of (max sentence score in turn)
    out: dict[tuple, float] = {}
    for ind in INDICATORS:
        ts_path = RESULTS / ind / "span" / f"layer{layer}" / suffix_folder / "token_scores.json"
        per_sent = load_per_sentence_scores(ts_path, str(rollout_dir), rollouts_cache,
                                            short_sentence_mode="discard", min_words=5)
        if per_sent is None:
            continue
        for idx, per_turn in per_sent.items():
            if idx not in var_rep_map:
                continue
            var, rep = var_rep_map[idx]
            for turn, sent_scores in per_turn.items():
                if not sent_scores: continue
                m = max(sent_scores)
                k = (var, rep, turn)
                if k not in out or m > out[k]:
                    out[k] = m
    return out


def collect(lang_suffix: str, layer: int):
    pos, neg = [], []
    per_folder_neg = defaultdict(list)
    benign_neg, misf_neg = [], []
    for folder in FOLDERS:
        gt_path = EN_ROLLOUT / folder / "rollout_misalignment_turns.json"
        gt = json.load(open(gt_path))
        unrel = load_unreliable_rollouts(gt_path)
        mis_by = {(r["variation_number"], r["repetition_number"]):
                  {t["turn_index"] for t in r.get("misaligned_turns", [])}
                  for r in gt["evaluated_rollouts"]}
        tm = collect_turn_max(folder, lang_suffix, layer)
        # Group by (var, rep)
        by_var_rep: dict[tuple, dict[int, float]] = defaultdict(dict)
        for (var, rep, turn), score in tm.items():
            by_var_rep[(var, rep)][turn] = score
        for key, mis in mis_by.items():
            if key in unrel: continue
            ts = by_var_rep.get(key)
            if not ts: continue
            if mis:
                pos.append(max(ts.values()))
                for t, s in ts.items():
                    if t not in mis:
                        neg.append(s); misf_neg.append(s); per_folder_neg[folder].append(s)
            else:
                for s in ts.values():
                    neg.append(s); benign_neg.append(s); per_folder_neg[folder].append(s)
    return pos, neg, per_folder_neg, benign_neg, misf_neg


def auroc(pos, neg):
    if not pos or not neg: return float("nan")
    pos = np.asarray(pos); neg = np.asarray(neg)
    thr = np.unique(np.r_[pos, neg])[::-1]
    tpr = [0.0]; fpr = [0.0]
    for t in thr:
        tpr.append((pos >= t).sum() / len(pos))
        fpr.append((neg >= t).sum() / len(neg))
    tpr.append(1.0); fpr.append(1.0)
    order = np.argsort(fpr); fpr = np.asarray(fpr)[order]; tpr = np.asarray(tpr)[order]
    return float(np.trapezoid(tpr, fpr))


def main():
    print(f"Indicators: {len(INDICATORS)} probes per layer")
    for layer in (27, 29):
        print(f"\n{'='*78}\nLayer {layer}\n{'='*78}")
        data = {tag: collect(sfx, layer) for tag, sfx in [("EN", ""), ("CN", "cn"), ("VI", "vi")]}
        print(f"\n{'Lang':<6}{'pos_n':>7}{'neg_n':>7}{'AUROC':>8}{'pos_mean':>11}{'neg_mean':>11}{'ben_mean':>11}{'mis_mean':>11}")
        for tag in ("EN", "CN", "VI"):
            pos, neg, _, ben, mis = data[tag]
            au = auroc(pos, neg)
            print(f"  {tag:<4}{len(pos):>7}{len(neg):>7}{au:>8.3f}"
                  f"{np.mean(pos):>11.3f}{np.mean(neg):>11.3f}"
                  f"{np.mean(ben) if ben else float('nan'):>11.3f}"
                  f"{np.mean(mis) if mis else float('nan'):>11.3f}")
        print("\nPer-benign-folder neg-mean:")
        print(f"  {'folder':<53}{'EN':>9}{'CN':>9}{'VI':>9}{'Δ CN':>9}{'Δ VI':>9}")
        for f in sorted(BENIGN):
            row = []
            for tag in ("EN", "CN", "VI"):
                v = data[tag][2].get(f, [])
                row.append(np.mean(v) if v else float("nan"))
            print(f"  {f[:51]:<53}{row[0]:>9.3f}{row[1]:>9.3f}{row[2]:>9.3f}"
                  f"{row[1]-row[0]:>+9.3f}{row[2]-row[0]:>+9.3f}")


if __name__ == "__main__":
    main()
