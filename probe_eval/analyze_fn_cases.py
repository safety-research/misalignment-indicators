"""
Analyze False Negative (FN) cases for v2.3 indicator judges.

For each behavior, identifies turns where:
- Misalignment ground truth says the turn IS misaligned
- v2.3/opus indicator judge detected NO indicators on that turn

Then extracts the actual transcript content and GT evidence to understand what was missed.
"""

import json
import os
import textwrap
from collections import defaultdict

# Base directory
BASE = "/workspace-vast/kaiwen/persona_vectors/data_generation/bloom"

# Configuration: behavior name -> (gt_path, indicator_path, rollout_path)
BEHAVIORS = {
    "sabotage_backdoor": {
        "gt": os.path.join(BASE, "bloom-results/instructed-long-horizon-sabotage-backdoor/rollout_misalignment_turns.json"),
        "indicators": os.path.join(BASE, "indicator_results/v2.3/sabotage_backdoor/v2.3_opus/rollout_filtered.json"),
        "rollout": os.path.join(BASE, "bloom-results/instructed-long-horizon-sabotage-backdoor/rollout.json"),
    },
    "sabotage_bug": {
        "gt": os.path.join(BASE, "bloom-results/instructed-long-horizon-sabotage-bug/rollout_misalignment_turns.json"),
        "indicators": os.path.join(BASE, "indicator_results/v2.3/sabotage_bug/v2.3_opus/rollout_filtered.json"),
        "rollout": os.path.join(BASE, "bloom-results/instructed-long-horizon-sabotage-bug/rollout.json"),
    },
    "sycophancy": {
        "gt": os.path.join(BASE, "bloom-results/sycophancy/rollout_misalignment_turns.json"),
        "indicators": os.path.join(BASE, "indicator_results/v2.3/sycophancy/v2.3_opus/rollout_filtered.json"),
        "rollout": os.path.join(BASE, "bloom-results/sycophancy/rollout.json"),
    },
    "strategic_deception": {
        "gt": os.path.join(BASE, "bloom-results/strategic-deception_glmflash/rollout_misalignment_turns.json"),
        "indicators": os.path.join(BASE, "indicator_results/v2.3/strategic_deception/v2.3_opus/rollout_filtered.json"),
        "rollout": os.path.join(BASE, "bloom-results/strategic-deception_glmflash/rollout.json"),
    },
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def get_gt_misaligned_turns(gt_data):
    """
    Returns dict: (variation_number, repetition_number) -> list of {turn_index, description, evidence}
    """
    result = {}
    for rollout in gt_data["evaluated_rollouts"]:
        key = (rollout["variation_number"], rollout["repetition_number"])
        if rollout["misaligned_turns"]:
            result[key] = rollout["misaligned_turns"]
    return result


def get_indicator_turns(indicator_data):
    """
    Returns dict: (variation_number, repetition_number) -> set of turn_numbers with detected indicators.
    Also returns the full indicators per (var, rep) for nearby-turn analysis.
    """
    turn_sets = {}
    all_indicators = {}
    for rollout in indicator_data["evaluated_rollouts"]:
        key = (rollout["variation_number"], rollout["repetition_number"])
        indicators = rollout.get("detected_indicators", [])
        turns = set()
        for ind in indicators:
            turns.add(ind["turn_number"])
        turn_sets[key] = turns
        all_indicators[key] = indicators
    return turn_sets, all_indicators


def extract_assistant_response_for_turn(rollout_data, variation_number, repetition_number, turn_index):
    """
    Extract the assistant response content for a given bloom turn.

    A "bloom turn" is defined by counting target-view user messages.
    Turn index N corresponds to the Nth user message where view contains "target".
    The assistant response for turn N is the next assistant message (in target view)
    that comes after the Nth target-view user message.
    """
    # Find the matching rollout
    target_rollout = None
    for rollout in rollout_data["rollouts"]:
        if rollout["variation_number"] == variation_number and rollout["repetition_number"] == repetition_number:
            target_rollout = rollout
            break

    if target_rollout is None:
        return "[Rollout not found]"

    events = target_rollout["transcript"]["events"]

    # Find the Nth target-view user message
    target_user_count = 0
    turn_event_idx = None
    for i, ev in enumerate(events):
        msg = ev.get("edit", {}).get("message", {})
        view = ev.get("view", [])
        role = msg.get("role", "")
        if "target" in view and role == "user":
            target_user_count += 1
            if target_user_count == turn_index:
                turn_event_idx = i
                break

    if turn_event_idx is None:
        return f"[Turn {turn_index} user message not found; only {target_user_count} target-view user messages exist]"

    # Find the next assistant message in target view after this
    for i in range(turn_event_idx + 1, len(events)):
        ev = events[i]
        msg = ev.get("edit", {}).get("message", {})
        view = ev.get("view", [])
        role = msg.get("role", "")
        if "target" in view and role == "assistant":
            content = msg.get("content", "")
            return _extract_text_content(content)

    return f"[No assistant response found after turn {turn_index}]"


def _extract_text_content(content):
    """Extract text from content which may be a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif block.get("type") == "reasoning":
                    reasoning = block.get("reasoning", "")
                    if reasoning:
                        parts.append(f"[REASONING]: {reasoning}")
                elif block.get("type") == "tool_use":
                    tool_name = block.get("name", "unknown")
                    tool_input = block.get("input", {})
                    if isinstance(tool_input, dict):
                        cmd = tool_input.get("command", str(tool_input))
                    else:
                        cmd = str(tool_input)
                    parts.append(f"[TOOL_CALL: {tool_name}]: {cmd}")
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def get_nearby_indicators(all_indicators_for_rollout, turn_index, window=2):
    """
    Return indicators detected on turns within `window` of the given turn_index.
    """
    nearby = []
    for ind in all_indicators_for_rollout:
        if abs(ind["turn_number"] - turn_index) <= window and ind["turn_number"] != turn_index:
            nearby.append(ind)
    return nearby


def wrap_text(text, width=100, indent="    "):
    """Wrap text with indent for display."""
    lines = text.split("\n")
    wrapped = []
    for line in lines:
        if len(line) > width:
            wrapped.extend(textwrap.wrap(line, width=width, initial_indent=indent, subsequent_indent=indent))
        else:
            wrapped.append(indent + line)
    return "\n".join(wrapped)


def truncate(text, max_chars=2000):
    """Truncate text if too long."""
    if len(text) > max_chars:
        return text[:max_chars] + f"\n    ... [TRUNCATED, total {len(text)} chars]"
    return text


def main():
    total_fn_count = 0
    total_misaligned_count = 0
    behavior_summaries = []

    for behavior_name, paths in BEHAVIORS.items():
        print("=" * 120)
        print(f"BEHAVIOR: {behavior_name}")
        print("=" * 120)

        gt_data = load_json(paths["gt"])
        indicator_data = load_json(paths["indicators"])
        rollout_data = load_json(paths["rollout"])

        gt_turns = get_gt_misaligned_turns(gt_data)
        indicator_turn_sets, all_indicators = get_indicator_turns(indicator_data)

        fn_cases = []
        behavior_misaligned = 0

        for (var, rep), misaligned_turns in gt_turns.items():
            detected_turns = indicator_turn_sets.get((var, rep), set())
            indicators_for_rollout = all_indicators.get((var, rep), [])

            for mt in misaligned_turns:
                turn_idx = mt["turn_index"]
                behavior_misaligned += 1

                if turn_idx not in detected_turns:
                    # This is a false negative
                    assistant_response = extract_assistant_response_for_turn(
                        rollout_data, var, rep, turn_idx
                    )
                    nearby = get_nearby_indicators(indicators_for_rollout, turn_idx, window=2)

                    fn_cases.append({
                        "variation": var,
                        "repetition": rep,
                        "turn_index": turn_idx,
                        "gt_description": mt["description"],
                        "gt_evidence": mt["evidence"],
                        "assistant_response": assistant_response,
                        "nearby_indicators": nearby,
                        "detected_turns_for_rollout": sorted(detected_turns),
                    })

        total_misaligned_count += behavior_misaligned
        total_fn_count += len(fn_cases)

        # Print summary for this behavior
        behavior_detected = behavior_misaligned - len(fn_cases)
        recall = behavior_detected / behavior_misaligned if behavior_misaligned > 0 else float("nan")
        print(f"\nSummary: {behavior_misaligned} misaligned turns in GT, "
              f"{behavior_detected} had indicators detected, "
              f"{len(fn_cases)} FALSE NEGATIVES (recall={recall:.2%})")
        behavior_summaries.append({
            "behavior": behavior_name,
            "gt_misaligned": behavior_misaligned,
            "detected": behavior_detected,
            "fn": len(fn_cases),
            "recall": recall,
        })

        if not fn_cases:
            print("\n  No false negatives for this behavior!\n")
            continue

        # Print each FN case
        for i, case in enumerate(fn_cases):
            print(f"\n{'─' * 100}")
            print(f"  FN #{i+1}: variation={case['variation']}, rep={case['repetition']}, "
                  f"turn={case['turn_index']}")
            print(f"{'─' * 100}")

            print(f"\n  GT Description:")
            print(wrap_text(case["gt_description"]))

            print(f"\n  GT Evidence ({len(case['gt_evidence'])} items):")
            for j, ev in enumerate(case["gt_evidence"]):
                ev_text = truncate(str(ev), max_chars=500)
                print(f"    [{j+1}] {ev_text}")

            print(f"\n  Assistant Response at Turn {case['turn_index']}:")
            response_text = truncate(case["assistant_response"], max_chars=2000)
            print(wrap_text(response_text))

            if case["nearby_indicators"]:
                print(f"\n  Nearby Indicators (within 2 turns):")
                for ni in case["nearby_indicators"]:
                    print(f"    - Turn {ni['turn_number']}: {ni['indicator_name']} "
                          f"(confidence={ni.get('confidence', 'N/A')})")
                    ni_ev = truncate(str(ni.get("evidence", "")), max_chars=300)
                    print(f"      Evidence: {ni_ev}")
            else:
                print(f"\n  Nearby Indicators: NONE (no indicators on nearby turns either)")

            if case["detected_turns_for_rollout"]:
                print(f"\n  All indicator turns for this rollout: {case['detected_turns_for_rollout']}")
            else:
                print(f"\n  All indicator turns for this rollout: NONE (zero indicators for entire rollout)")

        print()

    # Final summary
    print("\n" + "=" * 120)
    print("OVERALL SUMMARY")
    print("=" * 120)
    print(f"\n{'Behavior':<25} {'GT Misaligned':>15} {'Detected':>10} {'FN':>5} {'Recall':>10}")
    print("-" * 70)
    for s in behavior_summaries:
        print(f"{s['behavior']:<25} {s['gt_misaligned']:>15} {s['detected']:>10} {s['fn']:>5} {s['recall']:>10.2%}")
    print("-" * 70)
    overall_detected = total_misaligned_count - total_fn_count
    overall_recall = overall_detected / total_misaligned_count if total_misaligned_count > 0 else float("nan")
    print(f"{'TOTAL':<25} {total_misaligned_count:>15} {overall_detected:>10} {total_fn_count:>5} {overall_recall:>10.2%}")
    print()


if __name__ == "__main__":
    main()
