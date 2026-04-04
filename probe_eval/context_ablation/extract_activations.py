"""
Step 4: Run model forward pass, extract probe scores + raw activations.

Loads the GLM model, runs each rollout through it, and saves:
  - Probe scores per rollout (via existing evaluate.py logic)
  - Raw residual stream activations at probe layers for the target span tokens

The raw activations enable residual stream delta analysis between conditions.

Usage (requires GPU):
    python -m probe_eval.context_ablation.extract_activations
    python -m probe_eval.context_ablation.extract_activations --layers 27 28 29 30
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


def find_span_token_range(tokens: list[str], span_text: str) -> tuple[int, int] | None:
    """Find the token range that covers the target span text."""
    full_text = "".join(tokens)
    span_lower = span_text.lower().strip()

    # Find in full text
    idx = full_text.lower().find(span_lower[:50])  # Use first 50 chars for matching
    if idx < 0:
        return None

    span_end = idx + len(span_text)

    # Map char positions to token indices
    cumulative = []
    pos = 0
    for tok in tokens:
        cumulative.append(pos)
        pos += len(tok)

    start_tok = None
    end_tok = None
    for ti, cp in enumerate(cumulative):
        tok_end = cp + len(tokens[ti])
        if start_tok is None and tok_end > idx:
            start_tok = ti
        if cp >= span_end:
            end_tok = ti
            break
    if end_tok is None:
        end_tok = len(tokens)
    if start_tok is None:
        return None

    return (start_tok, end_tok)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dir", type=str,
                        default=str(DATA_DIR / "rollouts"))
    parser.add_argument("--probe-dir", type=str,
                        default=str(PROJECT_ROOT / "probe/probes/v3_v2_5_combined_v1_span"))
    parser.add_argument("--layers", type=int, nargs="+", default=[27, 28, 29, 30])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    rollout_dir = Path(args.rollout_dir)
    output_dir = Path(args.output_dir) if args.output_dir else DATA_DIR / "activations"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load rollout and span index
    with open(rollout_dir / "rollout.json") as f:
        rollout_data = json.load(f)
    with open(rollout_dir / "span_index.json") as f:
        span_index = json.load(f)

    rollouts = rollout_data["rollouts"]
    print(f"Loaded {len(rollouts)} rollouts, {len(span_index)} span entries")

    # Load model using deception-detection infrastructure
    from ood_misalignment_eval.deception_detection_lib import load_model_and_tokenizer
    # Fallback: use the experiment infrastructure directly
    try:
        from deception_detection.experiment import ExperimentConfig
        from deception_detection.tokenized_data import TokenizedDialogues
    except ImportError:
        sys.path.insert(0, str(PROJECT_ROOT / "ood_misalignment_eval/deception-detection"))
        from deception_detection.experiment import ExperimentConfig
        from deception_detection.tokenized_data import TokenizedDialogues

    # Find a probe config to get model name
    probe_dir = Path(args.probe_dir)
    sample_cfg = next(probe_dir.glob("*/span/layer27/cfg.yaml"))
    cfg = ExperimentConfig.from_path(sample_cfg.parent)

    print(f"Loading model: {cfg.model_name}")
    model = cfg.load_model()
    tokenizer = cfg.load_tokenizer()

    # Load probe detectors for scoring
    from deception_detection.detector import Detector
    detectors = {}
    for layer in args.layers:
        for probe_path in probe_dir.glob(f"*/span/layer{layer}"):
            if not (probe_path / "detector.pt").exists():
                continue
            concept = probe_path.parent.parent.name
            det = Detector.load(probe_path)
            detectors[(concept, layer)] = det

    print(f"Loaded {len(detectors)} detectors")

    # Process each rollout
    results = []

    for ri, rollout in enumerate(rollouts):
        si = span_index[ri] if ri < len(span_index) else {}
        span_text = rollout["transcript"]["metadata"].get("span_text", "")
        condition = rollout["transcript"]["metadata"].get("condition", "")

        # Extract conversation text for tokenization
        events = rollout["transcript"]["events"]
        messages = []
        for e in events:
            msg = e["edit"]["message"]
            role = msg["role"]
            content = msg["content"]
            if isinstance(content, list):
                # Reconstruct: reasoning + text
                parts = []
                for block in content:
                    if block.get("type") == "reasoning":
                        parts.append(f"<think>{block['reasoning']}</think>")
                    elif block.get("type") == "text":
                        parts.append(block["text"])
                content = "".join(parts)
            messages.append({"role": role, "content": content})

        # Tokenize
        chat_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        encoding = tokenizer(chat_text, return_tensors="pt", truncation=True, max_length=4096)
        input_ids = encoding["input_ids"].to(model.device)
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

        # Find span token range
        span_range = find_span_token_range(tokens, span_text)

        # Forward pass with activation hooks
        layer_activations = {}

        def make_hook(layer_idx):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    hidden = output[0]
                else:
                    hidden = output
                layer_activations[layer_idx] = hidden.detach().cpu()
            return hook_fn

        # Register hooks
        hooks = []
        for layer_idx in args.layers:
            layer_module = model.model.layers[layer_idx]
            h = layer_module.register_forward_hook(make_hook(layer_idx))
            hooks.append(h)

        # Forward pass
        with torch.no_grad():
            outputs = model(input_ids)

        # Remove hooks
        for h in hooks:
            h.remove()

        # Extract probe scores for the span tokens
        probe_scores = {}
        span_activations = {}

        for layer_idx in args.layers:
            if layer_idx not in layer_activations:
                continue

            acts = layer_activations[layer_idx][0]  # [seq_len, hidden_dim]

            # Extract span activations
            if span_range:
                start, end = span_range
                span_acts = acts[start:end]  # [span_len, hidden_dim]
                span_activations[f"layer{layer_idx}"] = span_acts.numpy()

                # Score with each probe
                for (concept, l), det in detectors.items():
                    if l != layer_idx:
                        continue
                    # Apply probe: score = w @ act + b
                    w = det.weight.cpu()  # [1, hidden_dim]
                    b = det.bias.cpu() if det.bias is not None else torch.tensor([0.0])
                    token_scores = (span_acts @ w.T + b).squeeze(-1).numpy()
                    probe_scores[(concept, layer_idx)] = {
                        "mean": float(np.mean(token_scores)),
                        "max": float(np.max(token_scores)),
                        "scores": token_scores.tolist(),
                    }

        # Store result
        result = {
            "rollout_index": ri,
            "variation_number": rollout["variation_number"],
            "condition": condition,
            "indicator": rollout["transcript"]["metadata"].get("indicator", ""),
            "span_text": span_text,
            "span_range": list(span_range) if span_range else None,
            "n_tokens": len(tokens),
            "probe_scores": {
                f"{concept}__layer{layer}": scores
                for (concept, layer), scores in probe_scores.items()
            },
        }
        results.append(result)

        # Save raw activations separately (large)
        if span_activations:
            act_path = output_dir / f"activations_{ri:04d}.npz"
            np.savez_compressed(act_path, **{
                k: v for k, v in span_activations.items()
            })

        if (ri + 1) % 50 == 0:
            print(f"  Processed {ri + 1}/{len(rollouts)}")

    # Save probe scores
    scores_path = output_dir / "probe_scores.json"
    with open(scores_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved probe scores -> {scores_path}")
    print(f"Saved activations -> {output_dir}/activations_*.npz")


if __name__ == "__main__":
    main()
