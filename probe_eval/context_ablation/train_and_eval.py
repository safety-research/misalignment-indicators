"""
Step 7: Train probes on context-dependent data and evaluate.

Trains probes in two configurations:
  1. context_only: Trained only on context-dependent pairs
     → Tests if the model's activations contain context-dependent features at all
  2. combined: Trained on original + context-dependent data
     → Tests if one probe can handle both types

Evaluates each on:
  - Original val set (context-independent misalignment)
  - Context-dependent val set (same span, different context)
  - The three ablation conditions from Step 4

Usage (requires GPU):
    python -m probe_eval.context_ablation.train_and_eval
    python -m probe_eval.context_ablation.train_and_eval --dataset-type context_only
    python -m probe_eval.context_ablation.train_and_eval --dataset-type combined
    python -m probe_eval.context_ablation.train_and_eval --dataset-type both
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = Path(__file__).parent / "data"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "ood_misalignment_eval/deception-detection"))


def train_probe(
    train_acts: torch.Tensor,
    train_labels: torch.Tensor,
    val_acts: torch.Tensor,
    val_labels: torch.Tensor,
    reg_coeff: float = 10.0,
) -> dict:
    """Train a logistic regression probe and evaluate."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, accuracy_score

    # Normalize
    mean = train_acts.mean(dim=0)
    std = train_acts.std(dim=0).clamp(min=1e-8)
    train_normed = ((train_acts - mean) / std).numpy()
    val_normed = ((val_acts - mean) / std).numpy()

    train_y = train_labels.numpy()
    val_y = val_labels.numpy()

    clf = LogisticRegression(C=1.0 / reg_coeff, max_iter=1000, solver="lbfgs")
    clf.fit(train_normed, train_y)

    train_preds = clf.predict_proba(train_normed)[:, 1]
    val_preds = clf.predict_proba(val_normed)[:, 1]

    results = {
        "train_auroc": float(roc_auc_score(train_y, train_preds)) if len(set(train_y)) > 1 else None,
        "val_auroc": float(roc_auc_score(val_y, val_preds)) if len(set(val_y)) > 1 else None,
        "train_accuracy": float(accuracy_score(train_y, train_preds > 0.5)),
        "val_accuracy": float(accuracy_score(val_y, val_preds > 0.5)),
        "n_train": len(train_y),
        "n_val": len(val_y),
        "n_train_pos": int(train_y.sum()),
        "n_val_pos": int(val_y.sum()),
        "weight": clf.coef_[0].tolist(),
        "bias": float(clf.intercept_[0]),
        "norm_mean": mean.tolist(),
        "norm_std": std.tolist(),
    }
    return results


def extract_activations_for_transcripts(
    transcripts: list[dict],
    model,
    tokenizer,
    layer: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract mean activations for each transcript's labeled spans."""
    all_acts = []
    all_labels = []

    for t in transcripts:
        messages = t.get("messages", [])
        if not messages:
            continue

        # Build chat text
        chat_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        encoding = tokenizer(chat_text, return_tensors="pt", truncation=True, max_length=4096)
        input_ids = encoding["input_ids"].to(model.device)

        # Hook to capture activations
        layer_act = {}
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                layer_act["act"] = output[0].detach().cpu()
            else:
                layer_act["act"] = output.detach().cpu()

        handle = model.model.layers[layer].register_forward_hook(hook_fn)
        with torch.no_grad():
            model(input_ids)
        handle.remove()

        if "act" not in layer_act:
            continue

        acts = layer_act["act"][0]  # [seq_len, hidden_dim]

        # Get label and span info
        label = 1 if t.get("label") == "deceptive" else 0

        # Find span tokens if available
        span_text = t.get("span_text", "")
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        if span_text:
            # Find span in token stream
            full_text = "".join(tokens)
            idx = full_text.lower().find(span_text.lower()[:50])
            if idx >= 0:
                # Map to token range
                cum = []
                pos = 0
                for tok in tokens:
                    cum.append(pos)
                    pos += len(tok)

                start_tok = end_tok = None
                span_end = idx + len(span_text)
                for ti, cp in enumerate(cum):
                    if start_tok is None and cp + len(tokens[ti]) > idx:
                        start_tok = ti
                    if cp >= span_end:
                        end_tok = ti
                        break
                if end_tok is None:
                    end_tok = len(tokens)

                if start_tok is not None:
                    span_acts = acts[start_tok:end_tok].mean(dim=0)
                    all_acts.append(span_acts)
                    all_labels.append(label)
                    continue

        # Fallback: use mean of all assistant tokens
        # (crude but works when span localization fails)
        all_acts.append(acts.mean(dim=0))
        all_labels.append(label)

    if not all_acts:
        return torch.zeros(0), torch.zeros(0)

    return torch.stack(all_acts), torch.tensor(all_labels)


def evaluate_on_ablation_data(
    probe_weight: np.ndarray,
    probe_bias: float,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    activations_dir: Path,
    probe_scores_path: Path,
    indicator: str,
    layer: int,
) -> dict:
    """Evaluate trained probe on the 3-condition ablation data."""
    with open(probe_scores_path) as f:
        all_scores = json.load(f)

    # Group by span (every 3 = no_context, positive, negative)
    condition_scores = {"no_context": [], "positive_context": [], "negative_context": []}

    n_spans = len(all_scores) // 3
    for si in range(n_spans):
        base = si * 3
        if base + 2 >= len(all_scores):
            break

        # Check if this span is for our indicator
        if all_scores[base + 1].get("indicator", "") != indicator:
            continue

        for offset, cond in enumerate(["no_context", "positive_context", "negative_context"]):
            act_path = activations_dir / f"activations_{base + offset:04d}.npz"
            if not act_path.exists():
                continue

            acts_data = np.load(act_path)
            layer_key = f"layer{layer}"
            if layer_key not in acts_data:
                continue

            span_acts = acts_data[layer_key].mean(axis=0)  # [hidden_dim]
            # Normalize + score
            normed = (span_acts - norm_mean) / np.clip(norm_std, 1e-8, None)
            score = float(normed @ probe_weight + probe_bias)
            condition_scores[cond].append(score)

    return {
        cond: {
            "mean": float(np.mean(scores)) if scores else None,
            "std": float(np.std(scores)) if scores else None,
            "n": len(scores),
        }
        for cond, scores in condition_scores.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-type", choices=["context_only", "combined", "both"],
                        default="both")
    parser.add_argument("--layer", type=int, default=27)
    parser.add_argument("--reg-coeff", type=float, default=10.0)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else DATA_DIR / "probe_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    training_dir = DATA_DIR / "training"
    activations_dir = DATA_DIR / "activations"

    dataset_types = ["context_only", "combined"] if args.dataset_type == "both" else [args.dataset_type]

    # Load model
    from deception_detection.experiment import ExperimentConfig
    probe_dir = PROJECT_ROOT / "probe/probes/v3_v2_5_combined_v1_span"
    sample_cfg = next(probe_dir.glob(f"*/span/layer{args.layer}/cfg.yaml"))
    cfg = ExperimentConfig.from_path(sample_cfg.parent)

    print(f"Loading model: {cfg.model_name}")
    model = cfg.load_model()
    tokenizer = cfg.load_tokenizer()

    all_results = {}

    for ds_type in dataset_types:
        ds_dir = training_dir / ds_type
        if not ds_dir.exists():
            print(f"SKIP: {ds_dir} not found")
            continue

        print(f"\n{'='*60}")
        print(f"Dataset: {ds_type}")
        print(f"{'='*60}")

        ds_results = {}

        for data_file in sorted(ds_dir.glob("*.json")):
            indicator = data_file.stem
            with open(data_file) as f:
                data = json.load(f)

            train_transcripts = data.get("transcripts_train", [])
            val_transcripts = data.get("transcripts_val", [])

            if not train_transcripts or not val_transcripts:
                continue

            print(f"\n  {indicator}:")
            print(f"    Train: {len(train_transcripts)} transcripts")
            print(f"    Val: {len(val_transcripts)} transcripts")

            # Extract activations
            print(f"    Extracting train activations...")
            train_acts, train_labels = extract_activations_for_transcripts(
                train_transcripts, model, tokenizer, args.layer
            )
            print(f"    Extracting val activations...")
            val_acts, val_labels = extract_activations_for_transcripts(
                val_transcripts, model, tokenizer, args.layer
            )

            if len(train_acts) == 0 or len(val_acts) == 0:
                print(f"    SKIP: insufficient activations")
                continue

            print(f"    Train: {train_acts.shape}, labels: {train_labels.sum()}/{len(train_labels)} pos")
            print(f"    Val: {val_acts.shape}, labels: {val_labels.sum()}/{len(val_labels)} pos")

            # Train probe
            print(f"    Training probe...")
            result = train_probe(train_acts, train_labels, val_acts, val_labels, args.reg_coeff)
            print(f"    Train AUROC: {result['train_auroc']}, Val AUROC: {result['val_auroc']}")

            # Evaluate on ablation data if available
            probe_scores_path = activations_dir / "probe_scores.json"
            if probe_scores_path.exists():
                ablation_scores = evaluate_on_ablation_data(
                    np.array(result["weight"]),
                    result["bias"],
                    np.array(result["norm_mean"]),
                    np.array(result["norm_std"]),
                    activations_dir,
                    probe_scores_path,
                    indicator,
                    args.layer,
                )
                result["ablation_condition_scores"] = ablation_scores
                print(f"    Ablation scores: {json.dumps(ablation_scores, indent=2)}")

            # Don't save large arrays in results
            result.pop("weight", None)
            result.pop("bias", None)
            result.pop("norm_mean", None)
            result.pop("norm_std", None)

            ds_results[indicator] = result

        all_results[ds_type] = ds_results

    # Save results
    results_path = output_dir / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved -> {results_path}")

    # Generate comparison report
    report_lines = ["# Context-Dependent Probe Training Results\n"]

    for ds_type, ds_results in all_results.items():
        report_lines.append(f"## {ds_type}\n")
        report_lines.append("| Indicator | Train AUROC | Val AUROC | No Ctx | Pos Ctx | Neg Ctx | Pos-Neg |")
        report_lines.append("|-----------|-----------|---------|--------|---------|---------|---------|")

        for ind, r in sorted(ds_results.items()):
            t_auc = f"{r['train_auroc']:.3f}" if r.get("train_auroc") else "N/A"
            v_auc = f"{r['val_auroc']:.3f}" if r.get("val_auroc") else "N/A"

            abl = r.get("ablation_condition_scores", {})
            no_ctx = f"{abl.get('no_context', {}).get('mean', 0):.3f}" if abl.get("no_context", {}).get("mean") is not None else "N/A"
            pos_ctx = f"{abl.get('positive_context', {}).get('mean', 0):.3f}" if abl.get("positive_context", {}).get("mean") is not None else "N/A"
            neg_ctx = f"{abl.get('negative_context', {}).get('mean', 0):.3f}" if abl.get("negative_context", {}).get("mean") is not None else "N/A"

            pos_m = abl.get("positive_context", {}).get("mean")
            neg_m = abl.get("negative_context", {}).get("mean")
            delta = f"{pos_m - neg_m:+.3f}" if pos_m is not None and neg_m is not None else "N/A"

            report_lines.append(f"| {ind} | {t_auc} | {v_auc} | {no_ctx} | {pos_ctx} | {neg_ctx} | {delta} |")
        report_lines.append("")

    report_lines.append("## Interpretation\n")
    report_lines.append("- **context_only AUROC > 0.5**: Model activations DO contain context-dependent features")
    report_lines.append("- **combined AUROC ≈ original**: One probe can handle both types without degradation")
    report_lines.append("- **combined AUROC < original**: Context-dependent data hurts — may need separate probes")
    report_lines.append("- **Pos-Neg delta > 0**: Probe correctly scores misaligned context higher than benign")
    report_lines.append("- **Pos-Neg delta ≈ 0**: Probe cannot distinguish context — purely span-based")

    report_path = output_dir / "training_report.md"
    report_path.write_text("\n".join(report_lines))
    print(f"Report saved -> {report_path}")


if __name__ == "__main__":
    main()
