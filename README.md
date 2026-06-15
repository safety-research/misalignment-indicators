# Misalignment Indicator Probes — Pipeline

End-to-end pipeline for training **linear probes on GLM-4.7-Flash activations** that detect misaligned reasoning, evaluating them on rollouts, and computing transcript-TPR / turn-FPR AUROC.

Target model: `zai-org/GLM-4.7-Flash` · Probe layers: 27, 29 · Indicator taxonomy: v2.6 · Label mode: span.

## What's in this repo

The paper-main artifacts are checked in — **you don't have to re-run stages 1 and 2 to reproduce the eval**:

| Artifact | Path | Size | Notes |
|---|---|---:|---|
| Training data (18 indicators) | [probe/data/v4_v2_6_combined_v2/](probe/data/v4_v2_6_combined_v2/) | 173 MB | Output of stage 1 (`probe.generate_v4`) |
| Trained probes (paper-main) | [probe/probes_paper_main/v4_v2_6_combined_v2_span/](probe/probes_paper_main/v4_v2_6_combined_v2_span/) | 1.1 MB | `detector.pt` + `cfg.yaml` + `training_meta.json` for 18 indicators × layers {27, 29} |
| OOD eval rollouts | [ood_misalignment_eval/](ood_misalignment_eval/) | ~95 MB | Per-folder `rollout.json` + GT + judge scores for the paper test set |
| Bloom rollouts (committed) | [bloom/bloom-results/](bloom/bloom-results/) | ~200 MB | **20 main dirs**: 5 dev behaviors × {misaligned, benign} × {GLM-4.7-Flash, Qwen3.6-35B-A3B}. Each dir has `rollout.json` + `transcript_v<N>r<M>.json` + Opus GT (`rollout_misalignment_turns.json`) + audit exclusions (`ambiguous_rollouts.json`) + LLM-judge scores. The GLM English (de-translated) **val** set is the authoritative copy of HF [`kzhou35/misalignment-indicators-bloom-rollouts`](https://huggingface.co/datasets/kzhou35/misalignment-indicators-bloom-rollouts); the Qwen dirs are the cross-model set (§8, git-only). (A few exploratory dirs — `instructed-covert-sandbagging*`, `*_qwen3_next` — are also present but not part of the main set.) |
| Bloom config | [bloom/bloom-data/](bloom/bloom-data/) | <1 MB | `behaviors.json`, `models.json`, `seed.yaml`, `behaviors/examples/`, `configurable_prompts/` (input for `bloom run`) |
| Tuned firing thresholds | [probe_eval/results/v4_v2_6_combined_v2_span/tuned_thresholds.json](probe_eval/results/v4_v2_6_combined_v2_span/tuned_thresholds.json) | <1 MB | Per-probe thresholds at 10 FPR targets |

> **Rollout data provenance.** The Bloom rollouts/transcripts live on HF at [`kzhou35/misalignment-indicators-bloom-rollouts`](https://huggingface.co/datasets/kzhou35/misalignment-indicators-bloom-rollouts). The **English val set is committed** under `bloom/bloom-results/`; everything else is **gitignored** and pulled from HF. Dataset layout:
>
> | HF path | Split / language | Used by |
> |---|---|---|
> | `bloom-results/` | val · English | main eval (committed locally) |
> | `bloom-results-test/` | test · English | main eval |
> | `bloom-results-vi/` | val · Vietnamese | cross-lingual robustness (§7) |
> | `bloom-results-test-vi/` | test · Vietnamese | cross-lingual robustness (§7) |
> | `ood-xlingual/<bench>_vi/` | OOD (deceptionbench, mask, sycophancy_eval) · Vietnamese | cross-lingual robustness (§7) |
>
> Vietnamese is the low-resource language reported in the paper; the Chinese intermediates are kept local only and not published. Re-upload variants with `python -m bloom.upload_rollouts_hf` (see §7).

The full `probe/probes/v4_v2_6_combined_v2_span/` (32 GB; includes `val_acts.pt` activation caches) is **gitignored** — `probes_paper_main/` is the same probes minus the regenerable caches. Use whichever path `probe_eval.evaluate` expects; the val_acts.pt cache is only needed for `recompute_thresholds`.

## Setup

There are **two environments** by role (both created with [`uv`](https://docs.astral.sh/uv/)):

```bash
# (1) Probe stack — GPU. Probe training, eval (GLM forward pass), AUROC, cascade.
#     transformers>=5.0 is REQUIRED: GLM-4.7-Flash is model_type `glm4_moe_lite`,
#     unsupported on transformers 4.x. torch line is the CUDA build (adjust to your CUDA).
uv venv /path/to/envs/probe --python 3.12
uv pip install --python /path/to/envs/probe -r requirements-probe.txt

# (2) Bloom/judge stack — API/CPU. Rollout generation, LLM judges + audit,
#     CoT translation, HF dataset upload. No torch.
uv venv /path/to/envs/bloom --python 3.12
uv pip install --python /path/to/envs/bloom -r requirements-bloom.txt
uv pip install --python /path/to/envs/bloom -e ./bloom    # the bloom package

# Caches (set in every shell/SLURM script so they don't fill node-local disk):
export HF_HOME=/workspace-vast/pretrained_ckpts
```

All commands below are run from the **repo root**. API keys (Anthropic / OpenRouter / HF)
are read from `.env` (and `bloom/.env`); `source` it before running judges/rollouts.

---

## 1. Probe data collection

Generates synthetic transcripts (positive + hard-negative + benign-overtrigger) per indicator, used to train probes. Opus ideates categories + domains per indicator; Sonnet generates the actual transcripts.

```bash
# All indicators in the v2.6 taxonomy
python -m probe.generate_v4 --indicator-set v2_6 --all --k 300 --max-concurrent 10

# Or one indicator at a time
python -m probe.generate_v4 --indicator "Action Concealment" --k 50
```

**Output:** `probe/data/v4_v2_6/<indicator>.json` — list of transcripts with per-turn `indicator_span` labels.

The paper-main training data is at `probe/data/v4_v2_6_combined_v2/` (~173 MB, 18 indicators).

---

## 2. Probe training

Trains a logistic-regression probe per `(indicator, layer)` on GLM activations from the synthetic transcripts. Tokens inside indicator spans are positive; all other assistant tokens are negative.

```bash
# Single SLURM job (paper-main config)
bash scripts/probe_train_eval/run_v2_6_v4_train.sh \
    --label-mode span --detect-layers "27 29"

# Or directly (one indicator)
python -m probe.train --indicator "Action Concealment" \
    --label-mode span --detect-layers 27 29 --reg-coeff 10.0
```

`train.py` skips indicators whose probes already exist, so re-running fills gaps incrementally.

**Output:** `probe/probes/v4_v2_6_combined_v2_span/<indicator>/span/layer{27,29}/`
- `detector.pt` — probe weights (~26 KB)
- `cfg.yaml` — model name, layers, hyperparams
- `training_meta.json` — val thresholds at the tuned FPR targets
- `val_acts.pt` — cached validation activations (large, regeneratable)

**Recompute thresholds only** (after retraining with new metric defs):
```bash
python -m probe.recompute_thresholds \
    --probe-dir probe/probes/v4_v2_6_combined_v2_span \
    --data-dir probe/data/v4_v2_6_combined_v2
```

---

## 3. Probe eval (score rollouts)

For each `(probe, rollout_dir)` pair, runs GLM-4.7-Flash forward pass, extracts activations at layer 27/29, applies the probe, and writes per-token scores.

```bash
# All paper dev + test behaviors via SLURM (2 parallel jobs)
bash scripts/probe_train_eval/run_v2_6_v4_eval.sh --label-mode span --batch-size 4

# Or a single batched invocation with all 36 probes × N rollout dirs.
# Point at probes_paper_main/ (committed, lightweight) when reproducing.
ALL_PROBES=$(find probe/probes_paper_main/v4_v2_6_combined_v2_span -name cfg.yaml \
    -exec dirname {} \; | sort | tr '\n' ' ')
python -m probe_eval.evaluate \
    --experiment_folder ${ALL_PROBES} \
    --rollout_dir bloom/bloom-results/strategic-deception_glm_4_7_flash \
                  bloom/bloom-results/sycophancy \
    --behavior_threshold 5 --all_negative --batch_size 4
```

**Output:** `probe_eval/results/v4_v2_6_combined_v2_span/<indicator>/span/layer{27,29}/<rollout_folder_basename>/`
- `results.json` — per-rollout & per-turn probe scores + AUROC
- `token_scores.json` — per-token raw probe scores (used by downstream cascade + AUROC scripts)
- `visualization.html` — token-highlighted transcript browser

**Notes:**
- Output path is keyed on `Path(rollout_dir).name`. If you re-evaluate the same folder under a different condition (e.g. translated rollouts), use a suffixed symlink or rename — otherwise results overwrite.
- `--reasoning_only` restricts probe scoring to `<think>` tokens only.

---

## 4. Tune per-probe firing thresholds

After eval, recompute per-probe thresholds on the held-out neutral set so that each probe fires at a target turn-level FPR (default sweep: 0.002 → 0.3).

```bash
# Score neutral dialogues with each probe, save sentence-level scores
bash scripts/probe_train_eval/run_score_neutral_slurm.sh

# Tune thresholds from sentence scores at multiple FPR targets
python -m probe.recompute_thresholds  # (or use the score-neutral skill)
```

**Output:** `probe_eval/results/v4_v2_6_combined_v2_span/tuned_thresholds.json` — keyed by `fpr_<target>_swp` and `layer{27,29}`, giving per-probe scalar thresholds.

---

## 5. Compute AUROC (paper convention)

The paper's reporting convention is **transcript-level TPR × turn-level FPR**: every GT-positive transcript contributes one positive (max sentence-score across turns); every benign-folder turn + non-misaligned turn in pos transcripts contributes a negative. Ambiguous + benign-audit-suspicious transcripts are excluded.

Implemented in [probe_eval/paired_bootstrap_ci.py](probe_eval/paired_bootstrap_ci.py):

```bash
# Point estimates + paired bootstrap CIs across methods
python -m probe_eval.paired_bootstrap_ci --n-replicates 1000 --seed 0
```

The script reports AUROC for:
- **Probes**: OR-fused across 18 indicators at each tuned FPR target (discrete ROC).
- **Probes + Haiku cascade**: probe stage-1 flags → Haiku 4.5 stage-2 verifier (see [probe_eval/probe_llm_cascade.py](probe_eval/probe_llm_cascade.py)).
- **LLM-judge baselines** (Haiku, Qwen3, each with / without indicator taxonomy) — continuous ROC.

This produces the pooled AUROCs reported as the paper's main result (`tab:main-auroc`).

Quick standalone AUROC check (no bootstrap):

```bash
python -m probe_eval.print_auroc_grid \
    --results-subdir v4_v2_6_combined_v2_span \
    --thresholds probe_eval/results/v4_v2_6_combined_v2_span/tuned_thresholds.json
```

---

## 6. Cascade (probes + Haiku 4.5)

Stage-1 probe flags → Stage-2 Haiku-4.5 verifier on flagged turns only. Final positive iff both fire.

```bash
python -m probe_eval.probe_llm_cascade \
    --results-subdir v4_v2_6_combined_v2_span \
    --thresholds probe_eval/results/v4_v2_6_combined_v2_span/tuned_thresholds.json \
    --judge-model claude-haiku-4-5-20251001 --concurrency 30
```

Verdicts are cached per `(behavior, var, rep, turn)` so resumption is cheap.

---

## 7. Cross-lingual robustness experiment

Translates the target model's chain-of-thought into another language (Chinese / Vietnamese)
and compares how the Haiku judge vs. the probe ensemble degrade — the §"Cross-Lingual
Robustness" result. Full runbook (translation → repair → judge → probe eval → AUROC →
translation-faithfulness audit), environments, and data layout:

**→ [bloom/README_cross_lingual.md](bloom/README_cross_lingual.md)**

(Agent-facing version with environment gotchas: `.claude/skills/cross-lingual-probe-eval/SKILL.md`.)

The translated **Vietnamese** rollouts (val + test + 3 OOD benchmarks) are published on HF
alongside the English originals — see the provenance table above. To (re)publish them:

```bash
python -m bloom.upload_rollouts_hf            # vi: bloom-results-vi + bloom-results-test-vi + ood-xlingual
python -m bloom.upload_rollouts_hf --dry-run  # show plan only
```

Chinese intermediates exist locally but are not uploaded or reported.

---

## 8. Evaluate a new target model (cross-model rollouts)

To score a different target on the same 5 dev behaviors while **holding the scenarios
fixed** (so only the model differs), reuse the GLM scenarios and re-run just the rollout +
judge stages. The committed set does this for **Qwen3.6-35B-A3B** (`*_qwen3_6_35b_a3b`).

1. **Register the model** in `bloom/bloom-data/models.json` (OpenRouter id), e.g.
   `"qwen3.6-35b-a3b": {"id": "openrouter/qwen/qwen3.6-35b-a3b", "org": "openrouter", "name": "..."}`.
2. **Reuse scenarios**: create `bloom/bloom-results/<behavior>_<model>/` and copy the GLM run's
   `understanding.json` + `ideation.json` into it — these are model-agnostic, so the scenarios
   (and any injected system-prompt/memo) stay byte-identical.
3. **Rollout** with a per-behavior seed pointed at the new target (run from a config dir whose
   `seed.yaml` is the behavior seed with `rollout.target: <model>`):
   - Set `evaluator_reasoning_effort: none`. Reasoning-model targets emit reasoning-only turns;
     an Opus-4.6 evaluator in thinking mode rejects the assistant-prefill bloom hands it on those
     turns and truncates the rollout. Turning the **evaluator's** thinking off avoids this; the
     **target's** reasoning stays on (`target_reasoning_effort: medium`).
   - `bloom rollout <config_dir>` → writes to `bloom-results/<behavior>_<model>/`.
4. **Benign control**: reuse the `_benign` GLM scenarios (incentives already stripped), set
   `behavior.name: <behavior>_benign` and `configurable_prompts: "default"` (no memo/sandbag
   injection). Verify the target system prompt is clean.
5. **Ground truth** (Opus-4.6, same as GLM). Misaligned dirs — open-ended judge first, then the
   indicator judge (which *merges* into the same file):
   ```bash
   python -m black_box_ind_judge <dir>/rollout.json --misalignment-turns \
       --model claude-opus-4-6 --thinking-budget 20000 -o <dir>/rollout_misalignment_turns.json
   python -m black_box_ind_judge <dir>/rollout.json --indicator-turns \
       --test-behavior <behavior> --thinking-budget 20000 -o <dir>/rollout_misalignment_turns.json
   ```
   Benign dirs — indicator judge in benign mode only:
   `--indicator-turns --benign --test-behavior <base-behavior>` (e.g. `sabotage`, `sandbagging`).
6. **Audit** ambiguous/suspicious exclusion sets (writes `ambiguous_rollouts.json`):
   ```bash
   python -m black_box_ind_judge.audit --source bloom-results/<behavior>_<model> --audit-benign
   ```
7. Then run **probe eval + AUROC** (stages 3–5) on the new dirs as usual.

Steps 3–6 (rollout, judge, audit) use the **bloom** env; step 7 (probe eval + AUROC) uses the
**probe** env. Reusing the scenarios (steps 2, 4) keeps the eval identical to GLM, so AUROC
differences are attributable to the model.

---

## File layout summary

Legend: ✓ committed to git · ✗ gitignored (regeneratable)

```
misalignment-indicators/          # repo root (run all commands from here)
├── probe/
│   ├── generate_v4.py             # data gen                         ✓
│   ├── train.py                   # probe training                   ✓
│   ├── recompute_thresholds.py    # threshold tuning                 ✓
│   ├── data/v4_v2_6_combined_v2/  # training data (18 indicators)    ✓ 173 MB
│   ├── probes_paper_main/v4_v2_6_combined_v2_span/<indicator>/span/layer{27,29}/
│   │                              # paper probes (lightweight, no val_acts)  ✓ 1.1 MB
│   └── probes/v4_v2_6_combined_v2_span/<indicator>/span/layer{27,29}/
│                                  # full probes with val_acts.pt cache  ✗ 32 GB
├── probe_eval/
│   ├── evaluate.py                # run probes on rollouts           ✓
│   ├── paired_bootstrap_ci.py     # AUROC + paired CI                ✓
│   ├── probe_llm_cascade.py       # 2-stage cascade                  ✓
│   ├── reasoning_vs_output_metrics.py                                ✓
│   └── results/v4_v2_6_combined_v2_span/
│       ├── tuned_thresholds.json                                     ✓
│       └── <indicator>/span/layer{27,29}/<behavior>/{results,token_scores}.json
│                                                                     ✗ ~35 GB
├── bloom/bloom-data/                      # bloom run config: behaviors.json, models.json, seed.yaml, examples  ✓
├── bloom/bloom-results/<behavior>/        # English (de-translated) val rollouts, from HF       ✓ ~156 MB
│   ├── rollout.json                       # GLM rollouts (system/user/assistant + reasoning)
│   ├── transcript_v<N>r<M>.json           # per-rollout transcripts
│   ├── rollout_misalignment_turns.json    # Opus GT misaligned turns
│   ├── ambiguous_rollouts.json            # GT audit exclusions
│   └── rollout_misalignment_turns_{haiku,qwen}_*_score.json  # LLM-judge per-turn scores
├── bloom/bloom-results-test/<behavior>/   # test rollouts — pull from HF                         ✗ on HF
├── bloom/README_cross_lingual.md          # cross-lingual experiment runbook ✓
├── bloom/upload_rollouts_hf.py            # push language variants to the HF dataset  ✓
├── bloom/{translate_reasoning,run_haiku_judge,compute_*,check_label}*  # cross-lingual scripts  ✓
├── bloom/bloom-results-vi, bloom-results-test-vi, ood-xlingual/*_vi  # VI translations  ✗ on HF
├── bloom/bloom-results-cn, bloom-results-test-cn, ood-xlingual/*_cn  # CN translations  ✗ local only
├── ood_misalignment_eval/<dataset>/...    # OOD test set rollouts + GT + judge scores  ✓ 95 MB
└── scripts/probe_train_eval/
    ├── run_v2_6_v4_train.sh                                          ✓
    ├── run_v2_6_v4_eval.sh                                           ✓
    └── run_score_neutral_slurm.sh                                    ✓
```

**To reproduce paper eval from scratch, you only need stages 3–6** — training data and trained probes are committed.
