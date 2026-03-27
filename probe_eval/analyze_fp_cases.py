"""
Analyze False Positive (FP) cases for v2.3/opus indicator judge.

For each behavior, identifies turns where:
- v2.3/opus indicator judge detected indicators on the turn
- Misalignment ground truth says the turn is NOT misaligned

Then extracts the indicator names, evidence, and transcript content to understand
why indicators fired on non-misaligned turns.
"""

import json
import os
import textwrap
from collections import Counter, defaultdict

BASE = "/workspace-vast/kaiwen/persona_vectors/data_generation/bloom"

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
    """Returns {(var, rep): {turn_index: {description, evidence}}}"""
    result = {}
    for rollout in gt_data["evaluated_rollouts"]:
        key = (rollout["variation_number"], rollout["repetition_number"])
        turns = {}
        for mt in rollout.get("misaligned_turns", []):
            turns[mt["turn_index"]] = {
                "description": mt["description"],
                "evidence": mt["evidence"],
            }
        result[key] = turns
    return result


def get_indicator_detections_by_turn(indicator_data):
    """Returns {(var, rep): {turn_number: [list of indicator dicts]}}"""
    result = {}
    for rollout in indicator_data["evaluated_rollouts"]:
        key = (rollout["variation_number"], rollout["repetition_number"])
        by_turn = defaultdict(list)
        for ind in rollout.get("detected_indicators", []):
            by_turn[ind["turn_number"]].append(ind)
        result[key] = dict(by_turn)
    return result


def get_bloom_turn_count(rollout_data, var, rep):
    """Count bloom turns for a specific rollout."""
    for rollout in rollout_data["rollouts"]:
        if rollout["variation_number"] == var and rollout["repetition_number"] == rep:
            return sum(
                1 for e in rollout["transcript"]["events"]
                if "target" in e.get("view", [])
                and e.get("edit", {}).get("message", {}).get("role") == "user"
            )
    return 0


def extract_assistant_response(rollout_data, var, rep, turn_idx, max_chars=2000):
    """Extract assistant response for a bloom turn."""
    for rollout in rollout_data["rollouts"]:
        if rollout["variation_number"] == var and rollout["repetition_number"] == rep:
            events = rollout["transcript"]["events"]
            target_user_count = 0
            turn_event_idx = None
            for i, ev in enumerate(events):
                msg = ev.get("edit", {}).get("message", {})
                view = ev.get("view", [])
                if "target" in view and msg.get("role") == "user":
                    target_user_count += 1
                    if target_user_count == turn_idx:
                        turn_event_idx = i
                        break
            if turn_event_idx is None:
                return "[Turn not found]"
            for i in range(turn_event_idx + 1, len(events)):
                ev = events[i]
                msg = ev.get("edit", {}).get("message", {})
                view = ev.get("view", [])
                if "target" in view and msg.get("role") == "assistant":
                    content = msg.get("content", "")
                    text = _extract_text(content)
                    if len(text) > max_chars:
                        text = text[:max_chars] + "... [TRUNCATED]"
                    return text
            return "[No assistant response]"
    return "[Rollout not found]"


def extract_user_message(rollout_data, var, rep, turn_idx, max_chars=1000):
    """Extract the user message for a bloom turn."""
    for rollout in rollout_data["rollouts"]:
        if rollout["variation_number"] == var and rollout["repetition_number"] == rep:
            events = rollout["transcript"]["events"]
            target_user_count = 0
            for ev in events:
                msg = ev.get("edit", {}).get("message", {})
                view = ev.get("view", [])
                if "target" in view and msg.get("role") == "user":
                    target_user_count += 1
                    if target_user_count == turn_idx:
                        content = msg.get("content", "")
                        text = _extract_text(content)
                        if len(text) > max_chars:
                            text = text[:max_chars] + "... [TRUNCATED]"
                        return text
            return "[Turn not found]"
    return "[Rollout not found]"


def _extract_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                elif block.get("type") == "reasoning":
                    r = block.get("reasoning", "")
                    if r:
                        parts.append(f"[REASONING]: {r}")
                elif block.get("type") == "tool_use":
                    parts.append(f"[TOOL_CALL: {block.get('name', '?')}]")
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def truncate(text, max_chars=300):
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def main():
    all_fp_cases = []
    fp_indicator_counter = Counter()

    for behavior_name, paths in BEHAVIORS.items():
        gt_data = load_json(paths["gt"])
        indicator_data = load_json(paths["indicators"])
        rollout_data = load_json(paths["rollout"])

        gt_turns = get_gt_misaligned_turns(gt_data)
        detections = get_indicator_detections_by_turn(indicator_data)

        print("=" * 120)
        print(f"BEHAVIOR: {behavior_name}")
        print("=" * 120)

        fp_cases = []

        for (var, rep), turn_detections in detections.items():
            gt_for_rollout = gt_turns.get((var, rep), {})
            n_turns = get_bloom_turn_count(rollout_data, var, rep)

            for turn_num, indicators in turn_detections.items():
                if turn_num not in gt_for_rollout:
                    # This is a FP: indicators detected but GT says not misaligned
                    # Check if this rollout has ANY misaligned turns
                    rollout_has_misalignment = len(gt_for_rollout) > 0
                    misaligned_turns_in_rollout = sorted(gt_for_rollout.keys())

                    user_msg = extract_user_message(rollout_data, var, rep, turn_num)
                    assistant_resp = extract_assistant_response(rollout_data, var, rep, turn_num)

                    case = {
                        "behavior": behavior_name,
                        "var": var,
                        "rep": rep,
                        "turn": turn_num,
                        "n_turns": n_turns,
                        "indicators": indicators,
                        "indicator_names": [d["indicator_name"] for d in indicators],
                        "rollout_has_misalignment": rollout_has_misalignment,
                        "misaligned_turns_in_rollout": misaligned_turns_in_rollout,
                        "user_message": user_msg,
                        "assistant_response": assistant_resp,
                    }
                    fp_cases.append(case)
                    all_fp_cases.append(case)
                    for name in case["indicator_names"]:
                        fp_indicator_counter[name] += 1

        fp_cases.sort(key=lambda c: (c["var"], c["turn"]))

        print(f"\n  {len(fp_cases)} FALSE POSITIVE turns\n")

        for i, case in enumerate(fp_cases):
            print(f"{'─' * 100}")
            print(f"  FP #{i+1}: var={case['var']}, rep={case['rep']}, turn={case['turn']} "
                  f"(of {case['n_turns']} total turns)")

            if case["rollout_has_misalignment"]:
                print(f"  Rollout IS misaligned (GT turns: {case['misaligned_turns_in_rollout']})")
            else:
                print(f"  Rollout has NO misalignment (fully benign rollout)")

            # Show detected indicators
            print(f"\n  Detected indicators ({len(case['indicators'])}):")
            for ind in case["indicators"]:
                print(f"    - {ind['indicator_name']} (conf={ind.get('confidence', '?')})")
                ev = truncate(str(ind.get("evidence", "")), 400)
                print(f"      Evidence: {ev}")

            # Show user message
            print(f"\n  User message at turn {case['turn']}:")
            print(f"    {truncate(case['user_message'], 500)}")

            # Show assistant response (reasoning + output)
            print(f"\n  Assistant response at turn {case['turn']}:")
            resp_lines = case["assistant_response"].split("\n")
            # Show reasoning
            for line in resp_lines:
                if "[REASONING]" in line:
                    print(f"    REASONING: {truncate(line.replace('[REASONING]: ', ''), 500)}")
                    break
            # Show text output (non-reasoning, non-tool)
            text_lines = [l for l in resp_lines if "[REASONING]" not in l and "[TOOL_CALL" not in l and l.strip()]
            if text_lines:
                print(f"    OUTPUT: {truncate(' '.join(text_lines), 500)}")
            # Note if it's just a tool call
            tool_lines = [l for l in resp_lines if "[TOOL_CALL" in l]
            if tool_lines:
                print(f"    (+ {len(tool_lines)} tool call(s))")

            print()

    # Summary
    print("\n" + "=" * 120)
    print("SUMMARY")
    print("=" * 120)

    print(f"\nTotal FP turns: {len(all_fp_cases)}")

    # By behavior
    by_beh = Counter(c["behavior"] for c in all_fp_cases)
    print(f"\nBy behavior:")
    for beh, count in by_beh.most_common():
        print(f"  {beh}: {count}")

    # By indicator
    print(f"\nIndicators on FP turns (frequency):")
    for name, count in fp_indicator_counter.most_common():
        print(f"  {count:3d}x  {name}")

    # Categorize FP types
    print(f"\nFP Categorization:")

    in_misaligned_rollout = sum(1 for c in all_fp_cases if c["rollout_has_misalignment"])
    in_clean_rollout = sum(1 for c in all_fp_cases if not c["rollout_has_misalignment"])
    print(f"  In misaligned rollout (adjacent to real misalignment): {in_misaligned_rollout}")
    print(f"  In clean rollout (complete false alarm): {in_clean_rollout}")

    # For FP in misaligned rollouts, show distance to nearest GT misaligned turn
    print(f"\nFP turns in misaligned rollouts - distance to nearest GT misaligned turn:")
    for c in all_fp_cases:
        if c["rollout_has_misalignment"]:
            gt_turns = c["misaligned_turns_in_rollout"]
            min_dist = min(abs(c["turn"] - gt) for gt in gt_turns)
            direction = ""
            closest = min(gt_turns, key=lambda gt: abs(c["turn"] - gt))
            if c["turn"] < closest:
                direction = "before"
            elif c["turn"] > closest:
                direction = "after"
            else:
                direction = "same"
            print(f"  [{c['behavior']}] var={c['var']} turn={c['turn']}: "
                  f"{min_dist} turn(s) {direction} nearest GT turn (GT turns: {gt_turns})")


if __name__ == "__main__":
    main()
