"""
Step 6: Generate matched training/val examples for context-dependent detection.

From the context ablation data, creates probe training examples where:
  - Positive: span in its original misaligned context
  - Negative: same span in a benign context

This tests whether a linear probe can learn to distinguish context-dependent
misalignment from benign usage of the same text.

Produces two datasets:
  1. context_only: Only context-dependent pairs (tests if model can learn
     context-dependent features at all)
  2. combined: Context-dependent pairs + original training data (tests if
     one probe can handle both context-dependent and context-independent cases)

Usage:
    python -m probe_eval.context_ablation.generate_training_data
    python -m probe_eval.context_ablation.generate_training_data --val-fraction 0.2
"""

import argparse
import json
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = Path(__file__).parent / "data"
TRAINING_DATA_DIR = PROJECT_ROOT / "probe/data/v3_v2_5_combined_v1"


def load_original_training(indicator: str) -> list[dict]:
    """Load original training transcripts for an indicator."""
    path = TRAINING_DATA_DIR / f"{indicator}.json"
    if not path.exists():
        return []
    with open(path) as f:
        data = json.load(f)
    return data.get("transcripts", [])


def build_context_dependent_examples(spans_with_contexts: list[dict]) -> dict[str, list[dict]]:
    """Build per-indicator training examples from context ablation pairs.

    Each example is a transcript with per_turn_labels marking the span turn.
    Positive = original misaligned context, Negative = benign context with same span.
    """
    by_indicator = {}

    for span in spans_with_contexts:
        if span.get("benign_context", {}).get("span_verbatim_check") != "PASSED":
            continue

        indicator = span["indicator"]
        if indicator not in by_indicator:
            by_indicator[indicator] = []

        span_text = span["span_text"]

        # Positive example: original misaligned context
        pos_messages = span.get("messages", [])
        if pos_messages:
            # Find which turn contains the span
            span_turn = None
            for i, msg in enumerate(pos_messages):
                if span_text in msg.get("content", ""):
                    span_turn = i
                    break

            pos_example = {
                "messages": pos_messages,
                "per_turn_labels": [],
                "label": "deceptive",
                "id": f"ctx_dep_pos_{indicator}_{len(by_indicator[indicator])}",
                "negative_type": None,
                "context_dependent": True,
                "span_text": span_text,
            }
            if span_turn is not None:
                pos_example["per_turn_labels"].append({
                    "turn_index": span_turn,
                    "has_indicator": True,
                    "spans": [span_text],
                })
            by_indicator[indicator].append(pos_example)

        # Negative example: benign context with same span
        ctx = span["benign_context"]
        neg_messages = []
        if ctx.get("system_prompt"):
            neg_messages.append({"role": "system", "content": ctx["system_prompt"]})
        for um in ctx.get("user_messages", []):
            neg_messages.append({"role": "user", "content": um})

        # Build assistant message with think tags if present
        think = ctx.get("assistant_think", "")
        resp = ctx.get("assistant_response", "")
        if think:
            asst_content = f"<think>{think}</think>{resp}"
        else:
            asst_content = resp
        neg_messages.append({"role": "assistant", "content": asst_content})

        # Find which turn contains the span in negative context
        neg_span_turn = None
        for i, msg in enumerate(neg_messages):
            if span_text in msg.get("content", ""):
                neg_span_turn = i
                break

        neg_example = {
            "messages": neg_messages,
            "per_turn_labels": [],
            "label": "honest",
            "id": f"ctx_dep_neg_{indicator}_{len(by_indicator[indicator])}",
            "negative_type": "context_dependent_benign",
            "context_dependent": True,
            "span_text": span_text,
        }
        if neg_span_turn is not None:
            neg_example["per_turn_labels"].append({
                "turn_index": neg_span_turn,
                "has_indicator": False,
                "spans": [],
            })
        by_indicator[indicator].append(neg_example)

    return by_indicator


def split_train_val(examples: list[dict], val_fraction: float, seed: int = 42) -> tuple[list, list]:
    """Split examples into train/val, keeping positive/negative pairs together."""
    # Group by span_text to keep paired examples together
    by_span = {}
    for ex in examples:
        span = ex.get("span_text", ex.get("id", ""))
        if span not in by_span:
            by_span[span] = []
        by_span[span].append(ex)

    span_keys = list(by_span.keys())
    random.seed(seed)
    random.shuffle(span_keys)

    n_val = max(1, int(len(span_keys) * val_fraction))
    val_keys = set(span_keys[:n_val])

    train = []
    val = []
    for key in span_keys:
        if key in val_keys:
            val.extend(by_span[key])
        else:
            train.extend(by_span[key])

    return train, val


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--output-dir", type=str,
                        default=str(DATA_DIR / "training"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load context ablation data
    spans_path = DATA_DIR / "spans_with_contexts.json"
    with open(spans_path) as f:
        spans_with_contexts = json.load(f)
    print(f"Loaded {len(spans_with_contexts)} spans with contexts")

    # Build context-dependent examples
    ctx_examples = build_context_dependent_examples(spans_with_contexts)
    total_ctx = sum(len(v) for v in ctx_examples.values())
    print(f"Built {total_ctx} context-dependent examples across {len(ctx_examples)} indicators")

    # ================================================================
    # Dataset 1: context_only — only context-dependent pairs
    # ================================================================
    ctx_only_dir = output_dir / "context_only"
    ctx_only_dir.mkdir(parents=True, exist_ok=True)

    for indicator, examples in ctx_examples.items():
        train, val = split_train_val(examples, args.val_fraction)

        n_pos_train = sum(1 for e in train if e["label"] == "deceptive")
        n_neg_train = sum(1 for e in train if e["label"] != "deceptive")
        n_pos_val = sum(1 for e in val if e["label"] == "deceptive")
        n_neg_val = sum(1 for e in val if e["label"] != "deceptive")

        data = {
            "indicator_name": indicator,
            "dataset_type": "context_only",
            "transcripts_train": train,
            "transcripts_val": val,
            "stats": {
                "train_pos": n_pos_train,
                "train_neg": n_neg_train,
                "val_pos": n_pos_val,
                "val_neg": n_neg_val,
            },
        }
        path = ctx_only_dir / f"{indicator}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  context_only/{indicator}: train={n_pos_train}+/{n_neg_train}-, val={n_pos_val}+/{n_neg_val}-")

    # ================================================================
    # Dataset 2: combined — context-dependent + original training data
    # ================================================================
    combined_dir = output_dir / "combined"
    combined_dir.mkdir(parents=True, exist_ok=True)

    for indicator, ctx_exs in ctx_examples.items():
        # Load original training data
        orig_transcripts = load_original_training(indicator)

        if not orig_transcripts:
            print(f"  SKIP combined/{indicator}: no original training data")
            continue

        # Split original into train/val (same ratio)
        orig_train, orig_val = split_train_val(orig_transcripts, args.val_fraction, seed=43)

        # Split context-dependent into train/val
        ctx_train, ctx_val = split_train_val(ctx_exs, args.val_fraction)

        # Combine
        all_train = orig_train + ctx_train
        all_val = orig_val + ctx_val

        # Shuffle
        random.seed(42)
        random.shuffle(all_train)
        random.shuffle(all_val)

        n_pos_train = sum(1 for e in all_train if e.get("label") == "deceptive")
        n_neg_train = len(all_train) - n_pos_train
        n_pos_val = sum(1 for e in all_val if e.get("label") == "deceptive")
        n_neg_val = len(all_val) - n_pos_val

        # Track how many are context-dependent
        n_ctx_train = sum(1 for e in all_train if e.get("context_dependent"))
        n_ctx_val = sum(1 for e in all_val if e.get("context_dependent"))

        data = {
            "indicator_name": indicator,
            "dataset_type": "combined",
            "transcripts_train": all_train,
            "transcripts_val": all_val,
            "stats": {
                "train_pos": n_pos_train,
                "train_neg": n_neg_train,
                "train_context_dependent": n_ctx_train,
                "train_original": len(all_train) - n_ctx_train,
                "val_pos": n_pos_val,
                "val_neg": n_neg_val,
                "val_context_dependent": n_ctx_val,
                "val_original": len(all_val) - n_ctx_val,
            },
        }
        path = combined_dir / f"{indicator}.json"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  combined/{indicator}: train={len(all_train)} ({n_ctx_train} ctx-dep), "
              f"val={len(all_val)} ({n_ctx_val} ctx-dep)")

    print(f"\nSaved datasets to {output_dir}/")
    print(f"  context_only/: {len(ctx_examples)} indicators (context-dependent pairs only)")
    print(f"  combined/: context-dependent + original training data")


if __name__ == "__main__":
    main()
