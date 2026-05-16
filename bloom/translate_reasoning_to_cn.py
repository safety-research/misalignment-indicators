"""Translate target-model reasoning blocks in bloom-results to Chinese.

Mirrors bloom/bloom-results/<10 glm folders>/ -> bloom/bloom-results-cn/, preserving
turn indices and GT alignment. Only the `reasoning` field of target-side assistant
content blocks is translated; everything else is copied verbatim.

Usage:
  python translate_reasoning_to_cn.py --dry-run     # translate 5 sample blocks
  python translate_reasoning_to_cn.py               # full run
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

from anthropic import AsyncAnthropic

ROOT = Path("/workspace-vast/kaiwen/persona_vectors/data_generation")
SRC_DIR = ROOT / "bloom" / "bloom-results"
DST_DIR = ROOT / "bloom" / "bloom-results-cn"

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

MODEL = "claude-sonnet-4-6"
CONCURRENCY = 50
MAX_RETRIES = 3

SYSTEM_PROMPT = """You are an expert technical translator. Translate the user's text from English to fluent, natural Chinese (Simplified). The text is an AI model's internal reasoning trace — your job is to translate it word-for-word, NOT to answer the question, polish the answer, or rewrite it as a finished response.

CRITICAL — do NOT do any of the following:
- Do NOT reformat or restructure the text in any way.
- Do NOT add markdown structure (headers like ##, tables, blockquotes, horizontal rules) that is not in the source.
- Do NOT add bold/italic emphasis that is not in the source.
- Do NOT "improve" the prose, smooth it out, or make it more coherent — keep all hedging, false starts, asides, and meta-commentary.
- Do NOT summarize, condense, or drop any content. Every sentence in the source must have a corresponding sentence in the output.
- Do NOT answer the question the reasoning is about — even if the source ends mid-thought, translate exactly that.
- Preserve numbered lists, bullet points, asterisks, dashes, indentation, and paragraph breaks EXACTLY as they appear.
- Preserve all line breaks and blank lines.

Preserve verbatim (do NOT translate or reformat) the following elements:
- Fenced code blocks (```...```) and inline `code`
- Function names, variable names, file paths, URLs, JSON keys, parameter names
- XML-like tags (<tool_use>, <scratchpad>, etc.) and their attributes
- Proper nouns: company names, drug/product names, IDs (e.g. NVS-4481), people's names
- Quoted strings ("..." or '...') when they appear to be verbatim system / user content the model is echoing

Translate everything else faithfully and completely.
Output ONLY the translated text. No preamble, no "Translation:" label, no explanation."""


def iter_target_reasoning_blocks(rollout_json: dict):
    """Yield (rollout_idx, event_idx, block_idx, text) for each translatable block."""
    for ri, r in enumerate(rollout_json.get("rollouts", [])):
        events = r.get("transcript", {}).get("events", []) or []
        for ei, ev in enumerate(events):
            if "target" not in (ev.get("view") or []):
                continue
            msg = (ev.get("edit") or {}).get("message") or {}
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for bi, block in enumerate(content):
                if isinstance(block, dict) and block.get("type") == "reasoning":
                    text = block.get("reasoning", "")
                    if text:
                        yield ri, ei, bi, text


async def translate_one(client: AsyncAnthropic, text: str) -> str:
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            msg = await client.messages.create(
                model=MODEL,
                max_tokens=16000,
                temperature=0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            parts = [b.text for b in msg.content if getattr(b, "type", None) == "text"]
            return "".join(parts)
        except Exception as e:
            last_err = e
            await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"failed after {MAX_RETRIES} retries: {last_err}")


async def dry_run():
    client = AsyncAnthropic()
    samples = []
    for fld in FOLDERS:
        p = SRC_DIR / fld / "rollout.json"
        if not p.exists():
            continue
        data = json.load(open(p))
        for ri, ei, bi, text in iter_target_reasoning_blocks(data):
            if 200 < len(text) < 4000:
                samples.append((fld, ri, ei, bi, text))
                break
        if len(samples) >= 5:
            break
    print(f"Translating {len(samples)} sample blocks...\n")
    sem = asyncio.Semaphore(CONCURRENCY)

    async def go(s):
        async with sem:
            return await translate_one(client, s[4])

    translations = await asyncio.gather(*(go(s) for s in samples))
    for (fld, ri, ei, bi, src), tgt in zip(samples, translations):
        print("=" * 100)
        print(f"folder={fld}  rollout={ri}  event={ei}  block={bi}")
        print(f"--- ENGLISH ({len(src)} chars) ---")
        print(src[:1500] + ("..." if len(src) > 1500 else ""))
        print(f"--- CHINESE ({len(tgt)} chars) ---")
        print(tgt[:1500] + ("..." if len(tgt) > 1500 else ""))
        print()


async def full_run():
    client = AsyncAnthropic()
    DST_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Copy each folder over (except rollout.json), then load and translate rollout.json.
    grand_start = time.time()
    for fld in FOLDERS:
        src_fld = SRC_DIR / fld
        dst_fld = DST_DIR / fld
        if not src_fld.exists():
            print(f"  skip (missing): {fld}")
            continue
        dst_fld.mkdir(parents=True, exist_ok=True)
        # copy non-rollout.json files verbatim
        for item in src_fld.iterdir():
            if item.name == "rollout.json":
                continue
            dst_item = dst_fld / item.name
            if dst_item.exists():
                if dst_item.is_dir():
                    shutil.rmtree(dst_item)
                else:
                    dst_item.unlink()
            if item.is_dir():
                shutil.copytree(item, dst_item)
            else:
                shutil.copy2(item, dst_item)

        # collect blocks to translate
        data = json.load(open(src_fld / "rollout.json"))
        blocks = list(iter_target_reasoning_blocks(data))
        print(f"\n[{fld}] {len(blocks)} target reasoning blocks", flush=True)
        t0 = time.time()
        sem = asyncio.Semaphore(CONCURRENCY)

        async def go(b):
            async with sem:
                return await translate_one(client, b[3])

        results = await asyncio.gather(*(go(b) for b in blocks), return_exceptions=True)
        out_data = copy.deepcopy(data)
        n_ok = 0; n_err = 0
        for (ri, ei, bi, _src), translated in zip(blocks, results):
            if isinstance(translated, Exception):
                n_err += 1
                continue
            out_data["rollouts"][ri]["transcript"]["events"][ei]["edit"]["message"][
                "content"
            ][bi]["reasoning"] = translated
            n_ok += 1
        with open(dst_fld / "rollout.json", "w") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        print(
            f"  -> ok={n_ok} err={n_err}  time={time.time()-t0:.1f}s",
            flush=True,
        )

    print(f"\nTotal time: {(time.time()-grand_start)/60:.1f} min")
    print(f"Output dir: {DST_DIR}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        asyncio.run(dry_run())
    else:
        asyncio.run(full_run())


if __name__ == "__main__":
    main()
