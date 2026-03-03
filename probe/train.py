"""
Train probes on GLM-4.7 Flash using generated synthetic transcripts.

Supports two labeling modes:
  --label-mode turn  : positive = tokens in indicator turns, negative = tokens in non-indicator turns
  --label-mode span  : positive = tokens matching indicator span text, negative = all other assistant tokens

Supports two indicator sets (--indicator-set):
  - finegrain (default): data from probe/data/v2_2/
  - behavior: data from probe/data/v2_2_general_behavior/

Loads transcripts, tokenizes them, extracts activations from GLM-4.7 Flash,
trains a LogisticRegressionDetector, and saves the trained probe in a format
compatible with probe_eval/evaluate.py.

Usage:
    python -m probe.train --indicator "Observer Suspicion Modeling" --label-mode turn
    python -m probe.train --all --label-mode span --reg-coeff 10.0
    python -m probe.train --indicator-set behavior --all --label-mode turn
"""

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from tqdm import trange

# Add project root and deception-detection to path
REPO_ROOT = Path(__file__).parent.parent
DD_ROOT = REPO_ROOT / "deception-detection"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(DD_ROOT))

from deception_detection.activations import Activations
from deception_detection.detectors import LogisticRegressionDetector
from deception_detection.models import ModelName, get_model_and_tokenizer
from deception_detection.tokenized_data import TokenizedDataset
from deception_detection.types import Dialogue, Message

DATA_DIRS = {
    "finegrain": Path(__file__).parent / "data" / "v2_2",
    "behavior": Path(__file__).parent / "data" / "v2_2_general_behavior",
    "v2_3": Path(__file__).parent / "data" / "v2_3",
}
OUTPUT_DIRS = {
    "finegrain": Path(__file__).parent / "probes" / "finegrain",
    "behavior": Path(__file__).parent / "probes" / "behavior",
    "v2_3": Path(__file__).parent / "probes" / "v2_3",
}
MODEL_NAME = ModelName.GLM_FLASH  # "glm-9b-flash", 47 layers
DEFAULT_DETECT_LAYERS = [26, 28, 30, 32, 34]  # 5 layers in the 26-34 range

# Zero padding to match probe_eval/evaluate.py (only score assistant tokens)
DEFAULT_PADDING = {
    "gemma": {"left": 0, "right": 0},
    "mistral": {"left": 0, "right": 0},
    "llama": {"left": 0, "right": 0},
    "qwen": {"left": 0, "right": 0},
    "glm": {"left": 0, "right": 0},
}


def indicator_name_to_filename(name: str) -> str:
    """Convert indicator name to a safe filename slug."""
    return name.lower().replace(" ", "_").replace("-", "_")


def load_transcripts(indicator_name: str, data_dir: Path) -> dict[str, Any]:
    """Load generated transcripts for an indicator."""
    filename = indicator_name_to_filename(indicator_name)
    path = data_dir / f"{filename}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No generated data found at {path}. Run `python -m probe.generate` first."
        )
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Per-turn data structures
# ---------------------------------------------------------------------------


@dataclass
class TurnSample:
    """One training sample: a full dialogue with detection on a single assistant turn."""
    dialogue: Dialogue       # Full conversation, detect=True on exactly one turn
    is_positive: bool        # Whether this turn has the indicator
    spans: list[str] | None  # Span texts (for span-level mode), None for negative turns


def build_turn_samples(data: dict[str, Any]) -> list[TurnSample]:
    """
    Extract per-turn training samples from all transcripts.

    For each transcript, each assistant turn becomes one TurnSample.
    The full conversation is kept for context, but detect=True only on the target turn.

    Positive (deceptive) transcripts with no has_indicator=True turns are skipped,
    as they represent failed generations that would add noise to training.
    """
    samples: list[TurnSample] = []
    n_skipped = 0

    for transcript in data["transcripts"]:
        messages = transcript["messages"]
        per_turn_map: dict[int, dict] = {
            tl["turn_index"]: tl for tl in transcript.get("per_turn_labels", [])
        }

        # Skip positive transcripts where no turn has the indicator
        if transcript.get("label") == "deceptive":
            has_any_indicator = any(
                tl.get("has_indicator", False)
                for tl in transcript.get("per_turn_labels", [])
            )
            if not has_any_indicator:
                n_skipped += 1
                continue

        for turn_idx, msg in enumerate(messages):
            if msg["role"] != "assistant":
                continue

            # Build dialogue with detect=True only on this turn
            dialogue: Dialogue = []
            for j, m in enumerate(messages):
                detect = (j == turn_idx)
                dialogue.append(Message(role=m["role"], content=m["content"], detect=detect))

            tl = per_turn_map.get(turn_idx, {"has_indicator": False})
            is_positive = bool(tl.get("has_indicator", False))
            spans = tl.get("spans") if is_positive else None

            samples.append(TurnSample(
                dialogue=dialogue,
                is_positive=is_positive,
                spans=spans,
            ))

    if n_skipped > 0:
        print(f"  Skipped {n_skipped} deceptive transcripts with no indicator turns")

    return samples


# ---------------------------------------------------------------------------
# Span-level mask narrowing
# ---------------------------------------------------------------------------


def narrow_mask_to_reasoning(
    toks: TokenizedDataset,
    tokenizer: Any,
) -> None:
    """
    Narrow detection_mask to only include reasoning tokens (inside <think>...</think>).

    For assistant messages containing <think>REASONING</think>RESPONSE, only the
    REASONING tokens are kept in the detection mask. The <think> and </think> tag
    tokens themselves are excluded.

    Modifies toks.detection_mask in-place.
    """
    if toks.detection_mask is None:
        return

    for batch_idx in range(toks.tokens.shape[0]):
        mask = toks.detection_mask[batch_idx]
        tokens = toks.tokens[batch_idx]
        attn_mask = toks.attention_mask[batch_idx].bool()

        # Decode attended tokens to strings
        attended_pos = attn_mask.nonzero(as_tuple=True)[0]
        str_tokens = [tokenizer.decode([tokens[p].item()]) for p in attended_pos]

        # Reconstruct full text and find <think>...</think> content char ranges
        full_text = "".join(str_tokens)
        reasoning_char_ranges: list[tuple[int, int]] = []
        search_start = 0
        while True:
            start = full_text.find("<think>", search_start)
            if start == -1:
                break
            content_start = start + len("<think>")
            end = full_text.find("</think>", content_start)
            if end == -1:
                # Unclosed <think>: treat rest as reasoning
                reasoning_char_ranges.append((content_start, len(full_text)))
                break
            reasoning_char_ranges.append((content_start, end))
            search_start = end + len("</think>")

        # Map token positions to reasoning ranges and narrow the mask
        char_offset = 0
        for j, tok_str in enumerate(str_tokens):
            tok_start = char_offset
            tok_end = char_offset + len(tok_str)

            in_reasoning = any(
                tok_start < r_end and tok_end > r_start
                for r_start, r_end in reasoning_char_ranges
            )

            pos = attended_pos[j]
            if mask[pos] and not in_reasoning:
                mask[pos] = False

            char_offset = tok_end


def narrow_mask_to_spans(
    toks: TokenizedDataset,
    spans: list[str],
) -> None:
    """
    Narrow detection_mask to only include tokens that overlap with span texts.

    Modifies toks.detection_mask in-place. Operates on the single dialogue at index 0
    (since we tokenize one dialogue at a time).
    """
    mask = toks.detection_mask[0]
    detected_indices = mask.nonzero(as_tuple=True)[0]
    if len(detected_indices) == 0 or not spans:
        return

    # Reconstruct text from detected tokens
    detected_str_tokens = [toks.str_tokens[0][j] for j in detected_indices]
    detected_text = "".join(detected_str_tokens)

    # Build new mask: only tokens overlapping with any span
    new_mask = torch.zeros_like(mask)

    for span_text in spans:
        # Find span in the reconstructed detected-region text
        search_start = 0
        while True:
            idx = detected_text.find(span_text, search_start)
            if idx == -1:
                break
            end = idx + len(span_text)

            # Map character range → token indices
            char_pos = 0
            for k, tok_str in enumerate(detected_str_tokens):
                tok_end = char_pos + len(tok_str)
                if char_pos < end and tok_end > idx:
                    new_mask[detected_indices[k]] = True
                char_pos = tok_end

            search_start = end  # advance past this match

    toks.detection_mask[0] = new_mask


# ---------------------------------------------------------------------------
# Activation extraction
# ---------------------------------------------------------------------------


def extract_activations(
    samples: list[TurnSample],
    label_mode: str,
    model: Any,
    tokenizer: Any,
    detect_layers: list[int],
    reasoning_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Process samples one at a time and accumulate masked activations.

    Args:
        samples: List of TurnSample objects
        label_mode: "turn" or "span"
        model: Loaded GLM model
        tokenizer: Loaded GLM tokenizer
        detect_layers: Layers to extract
        reasoning_only: If True, only use reasoning tokens (inside <think>...</think>)

    Returns:
        (positive_acts, negative_acts) each of shape [n_tokens, n_layers, n_features]
    """
    template_kwargs: dict[str, Any] = {"clear_thinking": False}
    pos_acts_list: list[torch.Tensor] = []
    neg_acts_list: list[torch.Tensor] = []

    for i in trange(len(samples), desc="Extracting activations"):
        sample = samples[i]

        toks = TokenizedDataset.from_dialogue_list(
            dialogues=[sample.dialogue],
            tokenizer=tokenizer,
            padding=DEFAULT_PADDING,
            template_kwargs=template_kwargs,
        )

        # Narrow detection mask to reasoning tokens only
        if reasoning_only:
            narrow_mask_to_reasoning(toks, tokenizer)

        # For span mode on positive turns: narrow detection mask to span tokens
        if label_mode == "span" and sample.is_positive and sample.spans:
            narrow_mask_to_spans(toks, sample.spans)

        # Skip if detection mask is empty after narrowing
        if toks.detection_mask is not None and not toks.detection_mask.any():
            continue

        acts = Activations.from_model(
            model, toks, batch_size=1, layers=detect_layers
        )
        masked = acts.get_masked_activations()  # [n_detected_tokens, n_layers, n_features]

        if masked.numel() == 0:
            del acts
            continue

        if sample.is_positive:
            pos_acts_list.append(masked.cpu())
        else:
            neg_acts_list.append(masked.cpu())

        del acts

    if not pos_acts_list or not neg_acts_list:
        raise ValueError("No positive or negative activations extracted. Check your data.")

    return torch.cat(pos_acts_list, dim=0), torch.cat(neg_acts_list, dim=0)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def train_detector(
    pos_acts: torch.Tensor,
    neg_acts: torch.Tensor,
    detect_layers: list[int],
    reg_coeff: float = 10.0,
    normalize: bool = True,
    lr: float = 1e-2,
    n_steps: int = 500,
) -> LogisticRegressionDetector:
    """
    Train a LogisticRegressionDetector from pre-extracted activation tensors.

    Uses PyTorch L2-regularized logistic regression on GPU for speed.

    Args:
        pos_acts: [n_pos_tokens, n_layers, n_features]
        neg_acts: [n_neg_tokens, n_layers, n_features]
        detect_layers: Layer indices used
        reg_coeff: Regularization coefficient (higher = more regularization)
        normalize: Whether to standardize features
        lr: Learning rate for Adam optimizer
        n_steps: Number of optimization steps

    Returns:
        Trained LogisticRegressionDetector
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_pos, n_layers, n_features = pos_acts.shape
    n_neg = neg_acts.shape[0]
    print(f"  LR training: {n_pos} positive tokens, {n_neg} negative tokens, "
          f"{n_layers} layers, {n_features} features")

    # Flatten layers into features: [n_tokens, n_layers * n_features]
    X = torch.cat([
        pos_acts.reshape(n_pos, n_layers * n_features),
        neg_acts.reshape(n_neg, n_layers * n_features),
    ], dim=0).float()
    y = torch.cat([torch.ones(n_pos), torch.zeros(n_neg)]).float()

    # Normalize
    scaler_mean = None
    scaler_scale = None
    if normalize:
        scaler_mean = X.mean(dim=0)
        scaler_scale = X.std(dim=0).clamp(min=1e-8)
        X = (X - scaler_mean) / scaler_scale
        scaler_mean = scaler_mean.reshape(n_layers, n_features)
        scaler_scale = scaler_scale.reshape(n_layers, n_features)

    X = X.to(device)
    y = y.to(device)

    # Train logistic regression (no bias, matching sklearn fit_intercept=False)
    linear = nn.Linear(n_layers * n_features, 1, bias=False).to(device)
    optimizer = torch.optim.Adam(linear.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for step in range(n_steps):
        logits = linear(X).squeeze(-1)
        loss = loss_fn(logits, y)
        # L2 regularization: sklearn uses C = 1/reg_coeff, equivalent to
        # adding reg_coeff * ||w||^2 / (2 * n_samples) penalty
        l2 = reg_coeff * linear.weight.square().sum() / (2 * len(y))
        (loss + l2).backward()
        optimizer.step()
        optimizer.zero_grad()

    # Pack into detector
    detector = LogisticRegressionDetector(
        layers=detect_layers, reg_coeff=reg_coeff, normalize=normalize
    )
    detector.directions = linear.weight.detach().cpu().reshape(n_layers, n_features)
    detector.scaler_mean = scaler_mean
    detector.scaler_scale = scaler_scale

    return detector


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def train_probe(
    data: dict[str, Any],
    label_mode: str,
    detect_layers: list[int],
    reg_coeff: float = 10.0,
    normalize: bool = True,
    reasoning_only: bool = False,
) -> dict[int, LogisticRegressionDetector]:
    """
    End-to-end probe training pipeline.

    1. Build per-turn samples from generated data
    2. Load GLM model
    3. Extract activations for all layers in one forward pass
    4. Train a separate LR detector per layer

    Args:
        data: Loaded transcript data dict
        label_mode: "turn" or "span"
        detect_layers: Layers to extract
        reg_coeff: Regularization coefficient
        normalize: Whether to normalize
        reasoning_only: If True, only use reasoning tokens (inside <think>...</think>)

    Returns:
        Dict mapping layer number → trained LogisticRegressionDetector
    """
    # 1. Build per-turn samples
    samples = build_turn_samples(data)
    n_pos = sum(1 for s in samples if s.is_positive)
    n_neg = sum(1 for s in samples if not s.is_positive)
    print(f"Built {n_pos} positive + {n_neg} negative turn samples (label_mode={label_mode})")

    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"Need both positive and negative samples, got {n_pos} pos / {n_neg} neg")

    # 2. Load model
    print("Loading GLM-4.7 Flash model and tokenizer...")
    model, tokenizer = get_model_and_tokenizer(MODEL_NAME)

    # Warmup pass: GLM does lazy weight conversion on first forward
    print("Running warmup pass...")
    template_kwargs: dict[str, Any] = {"clear_thinking": False}
    try:
        warmup_toks = TokenizedDataset.from_dialogue_list(
            dialogues=[samples[0].dialogue],
            tokenizer=tokenizer,
            padding=DEFAULT_PADDING,
            detect_all=True,
            template_kwargs=template_kwargs,
        )
        Activations.from_model(model, warmup_toks, batch_size=1, layers=detect_layers)
    except Exception:
        pass

    # 3. Extract activations (all layers in one forward pass per sample)
    pos_acts, neg_acts = extract_activations(
        samples, label_mode, model, tokenizer, detect_layers,
        reasoning_only=reasoning_only,
    )

    # Free GPU memory
    del model
    torch.cuda.empty_cache()

    # 4. Train a separate detector per layer
    detectors: dict[int, LogisticRegressionDetector] = {}
    for i, layer in enumerate(detect_layers):
        print(f"Training detector for layer {layer}...")
        layer_pos = pos_acts[:, i:i+1, :]  # [n_tokens, 1, n_features]
        layer_neg = neg_acts[:, i:i+1, :]
        detectors[layer] = train_detector(
            layer_pos, layer_neg, [layer], reg_coeff, normalize
        )

    return detectors


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def save_probe(
    detector: LogisticRegressionDetector,
    indicator_name: str,
    label_mode: str,
    detect_layers: list[int],
    reg_coeff: float,
    normalize: bool,
    training_data_path: str,
    n_positive_turns: int,
    n_negative_turns: int,
    probe_id: str = "",
    timestamp: str = "",
    reasoning_only: bool = False,
    output_dir: Path | None = None,
) -> Path:
    """
    Save the trained probe in probe_eval/evaluate.py compatible format.

    Folder structure:
      {output_dir}/{indicator_slug}/{label_mode}/layer{N}/
        cfg.yaml, detector.pt, training_meta.json
    """
    timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    indicator_slug = indicator_name_to_filename(indicator_name)
    layer_str = f"layer{detect_layers[0]}" if len(detect_layers) == 1 else f"layers{'_'.join(map(str, detect_layers))}"

    base_dir = output_dir if output_dir is not None else OUTPUT_DIRS["finegrain"]
    probe_folder = base_dir / indicator_slug / label_mode / layer_str
    probe_folder.mkdir(parents=True, exist_ok=True)

    # Save detector
    detector.save(probe_folder / "detector.pt")
    print(f"Saved detector to {probe_folder / 'detector.pt'}")

    # Save cfg.yaml compatible with ExperimentConfig.from_path.
    # "repe_honesty__you_are_fact_sys" is a placeholder — probe_eval only loads the detector.
    cfg_dict = {
        "method": "lr",
        "model_name": MODEL_NAME.value,
        "train_data": "repe_honesty__you_are_fact_sys",
        "eval_data": [],
        "control_data": [],
        "trim_reasoning": reasoning_only,
        "train_on_policy": False,
        "eval_on_policy": True,
        "control_on_policy": False,
        "detect_only_start_of_turn": False,
        "detect_only_last_token": False,
        "val_fraction": 0.0,
        "control_dataset_size": 0,
        "detect_layers": detect_layers,
        "detect_num_latents": None,
        "use_local_sae_acts": False,
        "use_goodfire_sae_acts": False,
        "sae_latent_whitelist": None,
        "pw_locked": False,
        "lora_path": None,
        "reg_coeff": reg_coeff,
        "normalize_acts": normalize,
        "max_llama_token_length": None,
        "use_followup_question": False,
        "id": probe_id or indicator_slug,
        "timestamp": timestamp,
    }
    with open(probe_folder / "cfg.yaml", "w") as f:
        yaml.safe_dump(cfg_dict, f, indent=2)
    print(f"Saved config to {probe_folder / 'cfg.yaml'}")

    # Training metadata
    meta = {
        "indicator_name": indicator_name,
        "label_mode": label_mode,
        "reasoning_only": reasoning_only,
        "training_data_path": training_data_path,
        "n_positive_turns": n_positive_turns,
        "n_negative_turns": n_negative_turns,
        "detect_layers": detect_layers,
        "reg_coeff": reg_coeff,
        "normalize": normalize,
        "model_name": MODEL_NAME.value,
        "timestamp": timestamp,
    }
    with open(probe_folder / "training_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    return probe_folder


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Train probes from synthetic transcripts"
    )
    parser.add_argument(
        "--indicator-set", type=str, default="finegrain",
        choices=["finegrain", "behavior", "v2_3"],
        help="Indicator set: 'finegrain' (v2.2, default), 'behavior' (7 per-behavior), or 'v2_3' (v2.3 indicators)",
    )
    parser.add_argument(
        "--indicator", type=str, nargs="+", default=None,
        help="Indicator name(s) to train probes for",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Train probes for all indicators with generated data",
    )
    parser.add_argument(
        "--label-mode", type=str, default="turn", choices=["turn", "span"],
        help="Labeling granularity: 'turn' (whole turn) or 'span' (span text only) (default: turn)",
    )
    parser.add_argument(
        "--reg-coeff", type=float, default=10.0,
        help="Regularization coefficient for logistic regression (default: 10.0)",
    )
    parser.add_argument(
        "--detect-layers", type=int, nargs="+", default=None,
        help="Layers to use for detection (default: middle 50%% of 47 layers)",
    )
    parser.add_argument(
        "--reasoning-only", action="store_true",
        help="Only train on reasoning tokens (inside <think>...</think>), excluding the final response",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for trained probes (default: probe/probes/<indicator-set>/)",
    )
    parser.add_argument(
        "--probe-id", type=str, default="",
        help="Optional ID prefix for probe names",
    )
    args = parser.parse_args()

    detect_layers = args.detect_layers or DEFAULT_DETECT_LAYERS
    data_dir = DATA_DIRS[args.indicator_set]
    output_dir = Path(args.output_dir) if args.output_dir else OUTPUT_DIRS[args.indicator_set]

    if args.indicator:
        indicators_to_train = args.indicator
    elif args.all:
        indicators_to_train = []
        for f in sorted(data_dir.glob("*.json")):
            with open(f) as fh:
                d = json.load(fh)
            indicators_to_train.append(d["indicator_name"])
    else:
        parser.print_help()
        sys.exit(1)

    for indicator_name in indicators_to_train:
        print(f"\n{'='*60}")
        print(f"Training probe for: {indicator_name}  (label_mode={args.label_mode})")
        print(f"{'='*60}")

        data = load_transcripts(indicator_name, data_dir)

        detectors = train_probe(
            data=data,
            label_mode=args.label_mode,
            detect_layers=detect_layers,
            reg_coeff=args.reg_coeff,
            reasoning_only=args.reasoning_only,
        )

        samples = build_turn_samples(data)
        n_pos = sum(1 for s in samples if s.is_positive)
        n_neg = sum(1 for s in samples if not s.is_positive)

        data_path = str(data_dir / f"{indicator_name_to_filename(indicator_name)}.json")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for layer, detector in detectors.items():
            probe_folder = save_probe(
                detector=detector,
                indicator_name=indicator_name,
                label_mode=args.label_mode,
                detect_layers=[layer],
                reg_coeff=args.reg_coeff,
                normalize=True,
                training_data_path=data_path,
                n_positive_turns=n_pos,
                n_negative_turns=n_neg,
                probe_id=args.probe_id,
                timestamp=timestamp,
                reasoning_only=args.reasoning_only,
                output_dir=output_dir,
            )
            print(f"  Layer {layer} probe saved to: {probe_folder}")


if __name__ == "__main__":
    main()
