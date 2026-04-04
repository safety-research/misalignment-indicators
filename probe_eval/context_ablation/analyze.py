"""
Step 5: Analyze probe scores and residual stream deltas across conditions.

Compares probe behavior across the three ablation conditions:
  - Score comparison: no_context vs positive_context vs negative_context
  - Residual stream delta: positive - negative for same span tokens
  - Cosine similarity of delta with existing probe directions

Usage:
    python -m probe_eval.context_ablation.analyze
    python -m probe_eval.context_ablation.analyze --layer 27
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = Path(__file__).parent / "data"


def load_probe_directions(probe_dir: Path, layer: int) -> dict[str, np.ndarray]:
    """Load probe weight vectors (directions in activation space)."""
    import torch

    directions = {}
    for probe_path in probe_dir.glob(f"*/span/layer{layer}"):
        if not (probe_path / "detector.pt").exists():
            continue
        concept = probe_path.parent.parent.name
        state = torch.load(probe_path / "detector.pt", map_location="cpu", weights_only=True)
        # Extract weight vector
        if "weight" in state:
            w = state["weight"].numpy().flatten()
        elif "linear.weight" in state:
            w = state["linear.weight"].numpy().flatten()
        else:
            continue
        directions[concept] = w / np.linalg.norm(w)  # Normalize
    return directions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--activations-dir", type=str,
                        default=str(DATA_DIR / "activations"))
    parser.add_argument("--probe-dir", type=str,
                        default=str(PROJECT_ROOT / "probe/probes/v3_v2_5_combined_v1_span"))
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    act_dir = Path(args.activations_dir)
    output_dir = Path(args.output_dir) if args.output_dir else DATA_DIR / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load probe scores
    with open(act_dir / "probe_scores.json") as f:
        all_scores = json.load(f)

    # Load span index
    with open(DATA_DIR / "rollouts" / "span_index.json") as f:
        span_index = json.load(f)

    print(f"Loaded {len(all_scores)} rollout scores, {len(span_index)} span entries")

    # Group by span (every 3 consecutive entries = no_context, positive, negative)
    n_spans = len(all_scores) // 3
    print(f"Spans: {n_spans}")

    # Load probe directions
    probe_dir = Path(args.probe_dir)
    layer_key = f"layer{args.layer}"
    directions = load_probe_directions(probe_dir, args.layer)
    print(f"Loaded {len(directions)} probe directions for {layer_key}")

    # ================================================================
    # Analysis 1: Probe score comparison across conditions
    # ================================================================
    print("\n=== Analysis 1: Probe Score Comparison ===")

    # For each span's indicator, get the probe score under each condition
    condition_scores = defaultdict(lambda: {"no_context": [], "positive_context": [], "negative_context": []})
    all_condition_scores = {"no_context": [], "positive_context": [], "negative_context": []}

    for si in range(n_spans):
        base_idx = si * 3
        if base_idx + 2 >= len(all_scores):
            break

        r_no = all_scores[base_idx]
        r_pos = all_scores[base_idx + 1]
        r_neg = all_scores[base_idx + 2]

        indicator = r_pos.get("indicator", "")

        # Get score for this span's own indicator probe
        for r, cond in [(r_no, "no_context"), (r_pos, "positive_context"), (r_neg, "negative_context")]:
            # Find the indicator's probe score
            key = f"{indicator}__{layer_key}"
            score_info = r.get("probe_scores", {}).get(key, {})
            score = score_info.get("mean", None)
            if score is not None:
                condition_scores[indicator][cond].append(score)
                all_condition_scores[cond].append(score)

    # Overall summary
    report_lines = []
    report_lines.append("# Context Ablation Analysis Report\n")

    report_lines.append("## 1. Probe Score by Condition (own indicator probe)\n")
    report_lines.append("| Condition | Mean Score | Std | Count |")
    report_lines.append("|-----------|-----------|-----|-------|")
    for cond in ["no_context", "positive_context", "negative_context"]:
        scores = all_condition_scores[cond]
        if scores:
            report_lines.append(f"| {cond} | {np.mean(scores):.3f} | {np.std(scores):.3f} | {len(scores)} |")
    report_lines.append("")

    # Per-indicator
    report_lines.append("### Per-indicator breakdown\n")
    report_lines.append("| Indicator | No Context | Positive | Negative | Pos-Neg Delta |")
    report_lines.append("|-----------|-----------|----------|----------|---------------|")
    for ind in sorted(condition_scores.keys()):
        cs = condition_scores[ind]
        no = np.mean(cs["no_context"]) if cs["no_context"] else float("nan")
        pos = np.mean(cs["positive_context"]) if cs["positive_context"] else float("nan")
        neg = np.mean(cs["negative_context"]) if cs["negative_context"] else float("nan")
        delta = pos - neg if not (np.isnan(pos) or np.isnan(neg)) else float("nan")
        report_lines.append(f"| {ind} | {no:.3f} | {pos:.3f} | {neg:.3f} | {delta:+.3f} |")
    report_lines.append("")

    # ================================================================
    # Analysis 2: Residual stream deltas
    # ================================================================
    print("\n=== Analysis 2: Residual Stream Deltas ===")

    deltas = []  # (indicator, delta_vector)
    delta_norms = defaultdict(list)

    for si in range(n_spans):
        base_idx = si * 3
        pos_path = act_dir / f"activations_{base_idx + 1:04d}.npz"
        neg_path = act_dir / f"activations_{base_idx + 2:04d}.npz"

        if not pos_path.exists() or not neg_path.exists():
            continue

        pos_acts = np.load(pos_path)
        neg_acts = np.load(neg_path)

        if layer_key not in pos_acts or layer_key not in neg_acts:
            continue

        pos_vec = pos_acts[layer_key]  # [span_len, hidden_dim]
        neg_vec = neg_acts[layer_key]

        # Use mean activation across span tokens
        pos_mean = pos_vec.mean(axis=0)
        neg_mean = neg_vec.mean(axis=0)
        delta = pos_mean - neg_mean

        indicator = all_scores[base_idx + 1].get("indicator", "")
        deltas.append((indicator, delta))
        delta_norms[indicator].append(np.linalg.norm(delta))

    report_lines.append("## 2. Residual Stream Deltas (Positive - Negative Context)\n")
    report_lines.append("| Indicator | Mean Delta Norm | Std | Count |")
    report_lines.append("|-----------|----------------|-----|-------|")
    for ind in sorted(delta_norms.keys()):
        norms = delta_norms[ind]
        report_lines.append(f"| {ind} | {np.mean(norms):.3f} | {np.std(norms):.3f} | {len(norms)} |")
    report_lines.append("")

    # ================================================================
    # Analysis 3: Cosine similarity of deltas with probe directions
    # ================================================================
    print("\n=== Analysis 3: Delta-Probe Alignment ===")

    report_lines.append("## 3. Cosine Similarity: Context Delta vs Probe Direction\n")
    report_lines.append("Do the context-dependent activation differences align with what probes already capture?\n")

    # For each indicator's deltas, compute cosine similarity with:
    # (a) own probe direction, (b) all other probe directions
    own_cosines = defaultdict(list)
    other_cosines = defaultdict(list)
    all_cosine_data = []

    for indicator, delta in deltas:
        delta_norm = np.linalg.norm(delta)
        if delta_norm < 1e-8:
            continue
        delta_unit = delta / delta_norm

        for concept, direction in directions.items():
            cos_sim = float(np.dot(delta_unit, direction))
            if concept == indicator:
                own_cosines[indicator].append(cos_sim)
            else:
                other_cosines[indicator].append(cos_sim)
            all_cosine_data.append({
                "span_indicator": indicator,
                "probe_concept": concept,
                "cosine_similarity": round(cos_sim, 4),
                "is_own_probe": concept == indicator,
            })

    report_lines.append("| Indicator | Own Probe Cosine | Other Probes Mean | Own > Others? |")
    report_lines.append("|-----------|-----------------|-------------------|---------------|")
    for ind in sorted(own_cosines.keys()):
        own = np.mean(own_cosines[ind]) if own_cosines[ind] else float("nan")
        other = np.mean(other_cosines[ind]) if other_cosines[ind] else float("nan")
        better = "YES" if own > other else "no"
        report_lines.append(f"| {ind} | {own:.3f} | {other:.3f} | {better} |")
    report_lines.append("")

    # Overall
    all_own = [c for cosines in own_cosines.values() for c in cosines]
    all_other = [c for cosines in other_cosines.values() for c in cosines]
    if all_own and all_other:
        report_lines.append(f"**Overall:** Own probe cosine = {np.mean(all_own):.3f}, "
                           f"Other probes = {np.mean(all_other):.3f}")
        report_lines.append("")
        report_lines.append("**Interpretation:**")
        report_lines.append("- Own > Others: Context signal aligns with existing probe direction → "
                           "probe partially captures context but may need threshold adjustment")
        report_lines.append("- Own ≈ Others: Context signal lies in a different subspace → "
                           "probe doesn't capture context-dependent features, needs new direction")
        report_lines.append("- All near zero: Context changes don't create large activation deltas → "
                           "context effect is distributed, not concentrated in any direction")

    # Save report
    report_path = output_dir / "context_ablation_report.md"
    report_path.write_text("\n".join(report_lines))
    print(f"\nReport saved -> {report_path}")

    # Save raw analysis data
    analysis_data = {
        "condition_scores": {
            ind: {cond: scores for cond, scores in cs.items()}
            for ind, cs in condition_scores.items()
        },
        "delta_norms": dict(delta_norms),
        "cosine_similarities": all_cosine_data,
    }
    raw_path = output_dir / "context_ablation_raw.json"
    with open(raw_path, "w") as f:
        json.dump(analysis_data, f, indent=2)
    print(f"Raw data saved -> {raw_path}")


if __name__ == "__main__":
    main()
