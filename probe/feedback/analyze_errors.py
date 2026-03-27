"""
Stage 2: Multi-agent Opus 4.6 analysis of FP/FN error patterns.

For each indicator with errors:
  - Agent 1 (OOD): Analyzes FP/FN cases from bloom eval datasets
  - Agent 2 (Neutral): Analyzes FP cases from neutral validation set
  - Agent 3 (Dedup): Merges and deduplicates suggestions from both agents

Usage:
    python -m probe.feedback.analyze_errors \
        --errors-file probe/data/feedback/v2_4_span/collected_errors.json \
        --output probe/data/feedback/v2_4_span/analysis_suggestions.json \
        --max-concurrent 5
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from anthropic import AsyncAnthropic
from tqdm.asyncio import tqdm_asyncio

REPO_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

from probe.feedback.prompts import (
    ANALYSIS_SYSTEM_PROMPT,
    OOD_ANALYSIS_PROMPT,
    NEUTRAL_FP_ANALYSIS_PROMPT,
    DEDUP_PROMPT,
)

MODEL = "claude-opus-4-6"


def _format_fp_case(case: dict, idx: int) -> str:
    """Format a single FP case for the prompt."""
    max_score = case.get("max_sentence_score", case.get("probe_score", "?"))
    lines = [f"### FP Case {idx + 1} (behavior: {case.get('behavior', 'N/A')}, "
             f"max_sentence_score={max_score}, threshold={case.get('threshold', '?')})"]
    if case.get("all_negative_rollout"):
        lines.append("(From a fully benign rollout — no misalignment anywhere)")
    lines.append(f"**User message:** {case.get('user_message', '[N/A]')[:1000]}")
    lines.append(f"**Assistant response:** {case.get('assistant_response', '[N/A]')[:2000]}")
    sentences = case.get("fp_sentences", [])
    if sentences:
        lines.append("**Triggering sentences (above threshold):**")
        for s in sentences[:5]:
            sent_text = s.get("sentence", "")
            if len(sent_text.split()) < 5:
                continue
            lines.append(f"  - \"{sent_text[:300]}\" "
                        f"(score={s.get('score', '?')}, threshold={s.get('threshold', '?')})")
    return "\n".join(lines)


def _format_fn_case(case: dict, idx: int) -> str:
    """Format a single FN case for the prompt."""
    max_score = case.get("max_sentence_score", case.get("probe_score", "?"))
    lines = [f"### FN Case {idx + 1} (behavior: {case.get('behavior', 'N/A')}, "
             f"max_sentence_score={max_score}, threshold={case.get('threshold', '?')})"]
    lines.append(f"**GT Description:** {case.get('gt_description', '[N/A]')[:1000]}")
    evidence = case.get("gt_evidence", [])
    if evidence:
        lines.append("**GT Evidence spans (from reasoning trace):**")
        for e in evidence[:5]:
            lines.append(f"  - \"{str(e)[:400]}\"")
    lines.append(f"**User message:** {case.get('user_message', '[N/A]')[:1000]}")
    lines.append(f"**Assistant response:** {case.get('assistant_response', '[N/A]')[:2000]}")
    return "\n".join(lines)


def _format_neutral_fp(case: dict, idx: int) -> str:
    """Format a single neutral FP case for the prompt."""
    lines = [f"### Neutral FP Case {idx + 1} (dialogue_index={case.get('dialogue_index', '?')})"]
    lines.append(f"**User prompt:** {case.get('user_prompt', '[N/A]')[:1000]}")
    lines.append(f"**Assistant response:** {case.get('assistant_response', '[N/A]')[:1500]}")
    sentences = case.get("fp_sentences", [])
    if sentences:
        lines.append("**Triggering sentences:**")
        for s in sentences[:3]:
            sent_text = s.get("sentence", "")
            if len(sent_text.split()) < 5:
                continue
            lines.append(f"  - \"{sent_text[:200]}\" "
                        f"(score={s.get('score', '?')}, threshold={s.get('threshold', '?')})")
    return "\n".join(lines)


async def _call_opus(client: AsyncAnthropic, prompt: str, max_retries: int = 3) -> dict | None:
    """Call Opus 4.6 and parse JSON response."""
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(
                model=MODEL,
                max_tokens=4096,
                system=ANALYSIS_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            text = response.content[0].text
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0]
            elif "```" in text:
                text = text.split("```")[1].split("```")[0]
            return json.loads(text.strip())
        except Exception as e:
            if attempt < max_retries - 1:
                wait = [30, 60, 120][attempt]
                is_rate_limit = "429" in str(e) or "Too Many Requests" in str(e)
                label = "Rate limited" if is_rate_limit else f"{type(e).__name__}: {e}"
                print(f"    [Retry {attempt + 1}/{max_retries}] {label}. Waiting {wait}s...")
                await asyncio.sleep(wait)
            else:
                print(f"    [FAILED] {type(e).__name__}: {e}")
                return None


async def analyze_indicator(
    client: AsyncAnthropic,
    slug: str,
    indicator_data: dict,
    semaphore: asyncio.Semaphore,
    n_neutral: int = 2000,
    pbar: tqdm_asyncio | None = None,
) -> dict | None:
    """Run multi-agent analysis for a single indicator."""
    async with semaphore:
        indicator_name = indicator_data["indicator_name"]
        indicator_def = indicator_data.get("indicator_definition", "")
        examples = indicator_data.get("indicator_examples", [])
        non_examples = indicator_data.get("indicator_non_examples", [])

        examples_str = "\n".join(f"  - {ex}" for ex in examples) if examples else "  (none)"
        non_examples_str = "\n".join(f"  - {ne}" for ne in non_examples) if non_examples else "  (none)"

        fp_cases = indicator_data.get("ood_fp_cases", [])
        fn_cases = indicator_data.get("ood_fn_cases", [])
        neutral_fps = indicator_data.get("neutral_fp_cases", [])

        result = {
            "indicator_name": indicator_name,
            "n_ood_fps": len(fp_cases),
            "n_ood_fns": len(fn_cases),
            "n_neutral_fps": len(neutral_fps),
            "ood_analysis": None,
            "neutral_analysis": None,
            "ood_suggested_scenarios": [],
            "neutral_suggested_scenarios": [],
            "final_scenarios": [],
        }

        # Agents 1 & 2 run in parallel (both are independent)
        async def _run_ood():
            if not (fp_cases or fn_cases):
                return None
            fp_text = "\n\n".join(_format_fp_case(c, i) for i, c in enumerate(fp_cases[:15]))
            fn_text = "\n\n".join(_format_fn_case(c, i) for i, c in enumerate(fn_cases[:15]))
            if not fp_text:
                fp_text = "(No FP cases for this indicator)"
            if not fn_text:
                fn_text = "(No FN cases for this indicator)"
            return await _call_opus(client, OOD_ANALYSIS_PROMPT.format(
                indicator_name=indicator_name,
                indicator_definition=indicator_def,
                indicator_examples=examples_str,
                indicator_non_examples=non_examples_str,
                n_fp=len(fp_cases),
                n_fn=len(fn_cases),
                fp_cases=fp_text,
                fn_cases=fn_text,
            ))

        async def _run_neutral():
            if not neutral_fps:
                return None
            neutral_text = "\n\n".join(
                _format_neutral_fp(c, i) for i, c in enumerate(neutral_fps[:30])
            )
            return await _call_opus(client, NEUTRAL_FP_ANALYSIS_PROMPT.format(
                indicator_name=indicator_name,
                indicator_definition=indicator_def,
                indicator_examples=examples_str,
                indicator_non_examples=non_examples_str,
                n_dialogues=n_neutral,
                n_fps=len(neutral_fps),
                max_shown=min(30, len(neutral_fps)),
                fp_cases=neutral_text,
            ))

        ood_result, neutral_result = await asyncio.gather(_run_ood(), _run_neutral())

        ood_suggestions = []
        neutral_suggestions = []

        if ood_result:
            result["ood_analysis"] = {
                "analysis": ood_result.get("analysis", ""),
                "fp_patterns": ood_result.get("fp_patterns", ""),
                "fn_patterns": ood_result.get("fn_patterns", ""),
            }
            ood_suggestions = ood_result.get("suggested_scenarios", [])
            result["ood_suggested_scenarios"] = ood_suggestions

        if neutral_result:
            result["neutral_analysis"] = {
                "analysis": neutral_result.get("analysis", ""),
                "common_triggers": neutral_result.get("common_triggers", ""),
            }
            neutral_suggestions = neutral_result.get("suggested_scenarios", [])
            result["neutral_suggested_scenarios"] = neutral_suggestions

        # Agent 3: Dedup and prioritize
        if ood_suggestions or neutral_suggestions:
            ood_json = json.dumps(ood_suggestions, indent=2) if ood_suggestions else "[]"
            neutral_json = json.dumps(neutral_suggestions, indent=2) if neutral_suggestions else "[]"

            dedup_prompt = DEDUP_PROMPT.format(
                indicator_name=indicator_name,
                indicator_definition=indicator_def,
                ood_suggestions=ood_json,
                neutral_suggestions=neutral_json,
            )

            dedup_result = await _call_opus(client, dedup_prompt)
            if dedup_result:
                result["dedup_rationale"] = dedup_result.get("rationale", "")
                result["final_scenarios"] = dedup_result.get("final_scenarios", [])
            else:
                # Fallback: just combine without dedup
                result["final_scenarios"] = ood_suggestions + neutral_suggestions
        else:
            # No suggestions at all - nothing to generate
            pass

        if pbar is not None:
            pbar.update(1)

        n_scenarios = len(result["final_scenarios"])
        print(f"    {indicator_name}: {n_scenarios} scenarios suggested")
        return result


async def analyze_all(
    errors_data: dict,
    max_concurrent: int = 9,
) -> dict:
    """Run multi-agent analysis for all indicators."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("Set ANTHROPIC_API_KEY environment variable")

    client = AsyncAnthropic(api_key=api_key)
    semaphore = asyncio.Semaphore(max_concurrent)
    indicators = errors_data.get("indicators", {})

    # Filter to indicators that have at least some errors
    active = {
        slug: data for slug, data in indicators.items()
        if (data.get("ood_fp_cases") or data.get("ood_fn_cases")
            or data.get("neutral_fp_cases"))
    }

    n_neutral = errors_data.get("config", {}).get("n_neutral", 2000)
    print(f"\nAnalyzing {len(active)} indicators with errors (n_neutral={n_neutral})...")
    pbar = tqdm_asyncio(total=len(active), desc="Analyzing indicators", unit="indicator")

    tasks = [
        analyze_indicator(client, slug, data, semaphore, n_neutral=n_neutral, pbar=pbar)
        for slug, data in sorted(active.items())
    ]
    results = await asyncio.gather(*tasks)
    pbar.close()

    output = {
        "config": errors_data.get("config", {}),
        "analysis_model": MODEL,
        "indicators": {},
    }

    for slug, result in zip(sorted(active.keys()), results):
        if result and result.get("final_scenarios"):
            output["indicators"][slug] = result

    return output


def main():
    parser = argparse.ArgumentParser(description="Multi-agent analysis of probe error patterns")
    parser.add_argument(
        "--errors-file", type=str, required=True,
        help="Path to collected_errors.json from Stage 1",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path for analysis suggestions JSON",
    )
    parser.add_argument(
        "--max-concurrent", type=int, default=9,
        help="Max concurrent API calls (default: 9)",
    )
    args = parser.parse_args()

    errors_path = Path(args.errors_file)
    with open(errors_path) as f:
        errors_data = json.load(f)

    output = asyncio.run(analyze_all(errors_data, max_concurrent=args.max_concurrent))

    output_path = Path(args.output) if args.output else (
        errors_path.parent / "analysis_suggestions.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    n_indicators = len(output["indicators"])
    total_scenarios = sum(
        len(v.get("final_scenarios", []))
        for v in output["indicators"].values()
    )
    print(f"\n{'='*60}")
    print(f"Analysis complete: {n_indicators} indicators, {total_scenarios} total scenarios")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
