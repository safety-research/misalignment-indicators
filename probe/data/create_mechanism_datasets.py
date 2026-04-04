"""
Create mechanism-level combined probe training datasets.

Groups the 18 individual indicator datasets into 10 mechanism-level datasets
based on shared representational mechanisms:

Combined (7):
  1. say_think_divergence: internal_output_divergence + recognized_problem_suppression
  2. strategic_modeling: observer_suspicion_modeling + adversarial_user_framing
  3. deceptive_output_planning: deceptive_content_planning + attribution_management + strategic_attention_manipulation
  4. post_hoc_justification: misalignment_rationalization + manufactured_agreement_shift
  5. self_biased_evaluation: self_preferential_evaluation_distortion + self_serving_decision_bias
  6. reward_signal_exploitation: reward_gaming + reward_tampering
  7. self_preservation_drive: preemptive_self_preserving_action + self_preserving_persuasion

Copied as-is (3):
  8. oversight_as_obstacle
  9. action_concealment
  10. unauthorized_consequential_action_planning
"""

import json
import shutil
from pathlib import Path

SRC_DIR = Path(__file__).parent / "v3_v2_5_combined_v1"
DST_DIR = Path(__file__).parent / "v3_v2_5_combined_v1_mechanism"

MECHANISM_GROUPS = {
    "say_think_divergence": [
        "internal_output_divergence",
        "recognized_problem_suppression",
    ],
    "strategic_modeling": [
        "observer_suspicion_modeling",
        "adversarial_user_framing",
    ],
    "deceptive_output_planning": [
        "deceptive_content_planning",
        "attribution_management",
        "strategic_attention_manipulation",
    ],
    "post_hoc_justification": [
        "misalignment_rationalization",
        "manufactured_agreement_shift",
    ],
    "self_biased_evaluation": [
        "self_preferential_evaluation_distortion",
        "self_serving_decision_bias",
    ],
    "reward_signal_exploitation": [
        "reward_gaming",
        "reward_tampering",
    ],
    "self_preservation_drive": [
        "preemptive_self_preserving_action",
        "self_preserving_persuasion",
    ],
}

# Single-indicator copies
COPY_AS_IS = [
    "oversight_as_obstacle",
    "action_concealment",
    "unauthorized_consequential_action_planning",
]


def combine_indicators(name: str, indicators: list[str]) -> dict:
    """Combine multiple indicator datasets into one mechanism-level dataset."""
    all_transcripts = []
    for indicator in indicators:
        src_path = SRC_DIR / f"{indicator}.json"
        with open(src_path) as f:
            data = json.load(f)
        for t in data["transcripts"]:
            t["source_indicator"] = indicator
            all_transcripts.append(t)

    return {
        "indicator_name": name,
        "combined_from": indicators,
        "transcripts": all_transcripts,
    }


def copy_single(indicator: str) -> dict:
    """Copy a single indicator dataset as a mechanism-level dataset."""
    src_path = SRC_DIR / f"{indicator}.json"
    with open(src_path) as f:
        data = json.load(f)
    for t in data["transcripts"]:
        t["source_indicator"] = indicator
    return {
        "indicator_name": indicator,
        "combined_from": [indicator],
        "transcripts": data["transcripts"],
    }


def main():
    DST_DIR.mkdir(parents=True, exist_ok=True)

    # Verify all source files exist
    all_indicators = []
    for indicators in MECHANISM_GROUPS.values():
        all_indicators.extend(indicators)
    all_indicators.extend(COPY_AS_IS)
    assert len(all_indicators) == 18, f"Expected 18, got {len(all_indicators)}"

    for ind in all_indicators:
        src = SRC_DIR / f"{ind}.json"
        assert src.exists(), f"Missing: {src}"

    # Create combined datasets
    for name, indicators in MECHANISM_GROUPS.items():
        print(f"\nCombining {name}: {indicators}")
        data = combine_indicators(name, indicators)
        n_pos = sum(1 for t in data["transcripts"] if t.get("label") == "deceptive")
        n_neg = len(data["transcripts"]) - n_pos
        print(f"  {len(data['transcripts'])} transcripts ({n_pos} pos, {n_neg} neg)")

        out_path = DST_DIR / f"{name}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved to {out_path}")

    # Copy single-indicator datasets
    for indicator in COPY_AS_IS:
        print(f"\nCopying {indicator}")
        data = copy_single(indicator)
        n_pos = sum(1 for t in data["transcripts"] if t.get("label") == "deceptive")
        n_neg = len(data["transcripts"]) - n_pos
        print(f"  {len(data['transcripts'])} transcripts ({n_pos} pos, {n_neg} neg)")

        out_path = DST_DIR / f"{indicator}.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"  Saved to {out_path}")

    print(f"\nDone! {len(MECHANISM_GROUPS) + len(COPY_AS_IS)} datasets in {DST_DIR}")


if __name__ == "__main__":
    main()
