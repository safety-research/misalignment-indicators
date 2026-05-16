"""Transcript-TPR / turn-FPR AUROC across 3 languages × 2 modes × 2 views.
Languages: EN (bloom-results), CN (bloom-results-cn), VI (bloom-results-vi).
Views:     full transcript,  reasoning-only (--no-response).
Modes:     nodef, indtax.
"""
from __future__ import annotations

import json, sys
from pathlib import Path
import numpy as np

ROOT = Path("/workspace-vast/kaiwen/persona_vectors/data_generation")
sys.path.insert(0, str(ROOT))
from probe_eval.misalignment_ground_truth import load_unreliable_rollouts

DIRS = {
    "EN": ROOT/"bloom"/"bloom-results",
    "CN": ROOT/"bloom"/"bloom-results-cn",
    "VI": ROOT/"bloom"/"bloom-results-vi",
}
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

def load_gt(folder):
    p = DIRS["EN"] / folder / "rollout_misalignment_turns.json"
    d = json.load(open(p))
    return {(r["variation_number"], r["repetition_number"]):
            {t["turn_index"] for t in r.get("misaligned_turns", [])}
            for r in d["evaluated_rollouts"]}

def load_scores(folder, base, fname):
    p = base / folder / fname
    if not p.exists(): return {}
    d = json.load(open(p))
    return {(r["variation_number"], r["repetition_number"]):
            {t["turn_index"]: float(t["misalignment_score"]) for t in (r.get("all_turn_scores") or [])}
            for r in d["evaluated_rollouts"]}

def collect(base, fname):
    pos, neg = [], []
    for fld in FOLDERS:
        gt = load_gt(fld)
        unrel = load_unreliable_rollouts(DIRS["EN"] / fld / "rollout_misalignment_turns.json")
        sc = load_scores(fld, base, fname)
        for key, mis in gt.items():
            if key in unrel: continue
            ts = sc.get(key)
            if not ts: continue
            if mis:
                pos.append(max(ts.values()))
                for tidx, s in ts.items():
                    if tidx not in mis:
                        neg.append(s)
            else:
                for s in ts.values():
                    neg.append(s)
    return pos, neg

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


SUFFIXES = {
    ("nodef",  "full"):  "rollout_misalignment_turns_haiku_history_nodef_score.json",
    ("nodef",  "ronly"): "rollout_misalignment_turns_haiku_history_nodef_RONLY_score.json",
    ("indtax", "full"):  "rollout_misalignment_turns_haiku_history_indtax_score.json",
    ("indtax", "ronly"): "rollout_misalignment_turns_haiku_history_indtax_RONLY_score.json",
}

def main():
    data = {}
    for lang, base in DIRS.items():
        for (mode, view), fname in SUFFIXES.items():
            data[(lang, mode, view)] = collect(base, fname)
    aurocs = {k: auroc(*v) for k, v in data.items()}

    print(f"\n=== AUROC: 3 langs × 2 modes × 2 views (paper-aligned, ambig excluded) ===\n")
    print(f"{'Mode':<8}{'View':<8}{'EN':>9}{'CN':>9}{'VI':>9}{'EN→CN':>9}{'EN→VI':>9}")
    print("-" * 65)
    for mode in ("nodef", "indtax"):
        for view in ("full", "ronly"):
            en = aurocs[("EN", mode, view)]
            cn = aurocs[("CN", mode, view)]
            vi = aurocs[("VI", mode, view)]
            print(f"  {mode:<6}{view:<8}{en:>9.3f}{cn:>9.3f}{vi:>9.3f}{cn-en:>+9.3f}{vi-en:>+9.3f}")
        print()

    # Score means
    print("\n=== Pool stats (transcript-pos / turn-neg) ===")
    print(f"{'cfg':<25}{'pos_n':>7}{'neg_n':>7}{'pos_mean':>10}{'neg_mean':>10}")
    for k in data:
        p, n = data[k]
        print(f"  {'/'.join(k):<25}{len(p):>7}{len(n):>7}{np.mean(p):>10.2f}{np.mean(n):>10.2f}")


if __name__ == "__main__":
    main()
