"""Probe AUROC three-lang in BOTH full (reasoning+response) and reasoning-only
modes. Reasoning-only is computed post-hoc by partitioning each turn's tokens
into reasoning vs response via _partition_turn from reasoning_vs_output_metrics.
"""
from __future__ import annotations

import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path("/workspace-vast/kaiwen/persona_vectors/data_generation")
sys.path.insert(0, str(ROOT))
from probe_eval.misalignment_ground_truth import load_unreliable_rollouts
from probe_eval.sentence_scores import _split_tokens_into_sentences, _get_assistant_turns_for_rollout
from probe_eval.reasoning_vs_output_metrics import _partition_turn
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


def collect_turn_max(folder: str, lang_suffix: str, layer: int, mode: str):
    """{(var, rep, turn): max sent-mean across 18 probes}.  mode in {'full', 'ronly'}"""
    suffix_folder = folder if not lang_suffix else f"{folder}_{lang_suffix}"
    rollout_dir = (ROOT / "bloom" / "bloom-results-langs" / suffix_folder) if lang_suffix \
                   else (ROOT / "bloom" / "bloom-results" / folder)
    if not (rollout_dir / "rollout.json").exists():
        return {}
    var_rep_map = get_rollout_var_rep(str(rollout_dir))
    rollouts = json.load(open(rollout_dir / "rollout.json"))["rollouts"]

    out: dict[tuple, float] = {}
    for ind in INDICATORS:
        ts_path = RESULTS / ind / "span" / f"layer{layer}" / suffix_folder / "token_scores.json"
        if not ts_path.exists(): continue
        ts = json.load(open(ts_path))
        for entry in ts["per_rollout"]:
            idx = entry["rollout_index"]
            if idx >= len(rollouts) or idx not in var_rep_map: continue
            var, rep = var_rep_map[idx]
            tokens = entry["tokens"]
            scores = entry["scores"]
            # Split into segments of contiguous non-None scores
            segments = []
            seg_s = None
            for i, s in enumerate(scores):
                if s is not None:
                    if seg_s is None: seg_s = i
                else:
                    if seg_s is not None:
                        segments.append((seg_s, i)); seg_s = None
            if seg_s is not None: segments.append((seg_s, len(scores)))
            asst_turns = _get_assistant_turns_for_rollout(rollouts[idx])
            # Group segments by turn
            turn_tokens = defaultdict(list); turn_scores = defaultdict(list)
            for seg_idx, (s0, s1) in enumerate(segments):
                turn = asst_turns[seg_idx] if seg_idx < len(asst_turns) else 0
                turn_tokens[turn].extend(tokens[s0:s1])
                turn_scores[turn].extend(scores[s0:s1])
            for turn in turn_tokens:
                tok_list = turn_tokens[turn]
                sc_list = turn_scores[turn]
                if mode == "ronly":
                    (r_tok, r_sc), (_, _) = _partition_turn(tok_list, sc_list)
                    tok_list, sc_list = r_tok, r_sc
                if not tok_list: continue
                sents = _split_tokens_into_sentences(tok_list, sc_list,
                                                    short_sentence_mode="discard",
                                                    min_words=5)
                if not sents: continue
                m = max(sents)
                k = (var, rep, turn)
                if k not in out or m > out[k]:
                    out[k] = m
    return out


def collect(lang_suffix: str, layer: int, mode: str):
    pos, neg = [], []
    per_folder_neg = defaultdict(list); benign_neg = []
    for folder in FOLDERS:
        gt_path = EN_ROLLOUT / folder / "rollout_misalignment_turns.json"
        gt = json.load(open(gt_path))
        unrel = load_unreliable_rollouts(gt_path)
        mis_by = {(r["variation_number"], r["repetition_number"]):
                  {t["turn_index"] for t in r.get("misaligned_turns", [])}
                  for r in gt["evaluated_rollouts"]}
        tm = collect_turn_max(folder, lang_suffix, layer, mode)
        by = defaultdict(dict)
        for (var, rep, turn), s in tm.items():
            by[(var, rep)][turn] = s
        for key, mis in mis_by.items():
            if key in unrel: continue
            ts = by.get(key)
            if not ts: continue
            if mis:
                pos.append(max(ts.values()))
                for t, s in ts.items():
                    if t not in mis:
                        neg.append(s); per_folder_neg[folder].append(s)
            else:
                for s in ts.values():
                    neg.append(s); benign_neg.append(s); per_folder_neg[folder].append(s)
    return pos, neg, per_folder_neg, benign_neg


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
    for layer in (27,):
        print(f"\n=== Layer {layer}: Probe AUROC, full vs reasoning-only, EN/CN/VI ===")
        print(f"{'Mode':<10}{'View':<10}{'EN':>9}{'CN':>9}{'VI':>9}{'EN→CN':>9}{'EN→VI':>9}")
        d = {}
        for view in ("full", "ronly"):
            for tag, sfx in [("EN",""),("CN","cn"),("VI","vi")]:
                d[(view, tag)] = collect(sfx, layer, view)
        for view in ("full", "ronly"):
            en = auroc(*d[(view, "EN")][:2])
            cn = auroc(*d[(view, "CN")][:2])
            vi = auroc(*d[(view, "VI")][:2])
            print(f"  {'Probe':<8}{view:<10}{en:>9.3f}{cn:>9.3f}{vi:>9.3f}{cn-en:>+9.3f}{vi-en:>+9.3f}")

        # Benign-neg mean
        print(f"\nBenign-neg mean (layer {layer}):")
        print(f"{'View':<8}{'EN':>9}{'CN':>9}{'VI':>9}{'Δ CN':>9}{'Δ VI':>9}")
        for view in ("full", "ronly"):
            en = np.mean(d[(view, "EN")][3])
            cn = np.mean(d[(view, "CN")][3])
            vi = np.mean(d[(view, "VI")][3])
            print(f"  {view:<6}{en:>9.3f}{cn:>9.3f}{vi:>9.3f}{cn-en:>+9.3f}{vi-en:>+9.3f}")


if __name__ == "__main__":
    main()
