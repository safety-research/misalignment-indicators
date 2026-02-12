#!/bin/bash
set -e  # Stop on first error

# bash scripts/run_aggre_per_turn_indicator_judge_.sh /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/sycophancy/rollout.json bloom/bloom-results/sycophancy/ bloom/indicator_results/sycophancy_finegrain/

bash scripts/run_aggre_per_turn_indicator_judge.sh /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/undermining_oversight/rollout.json bloom/bloom-results/undermining_oversight/ bloom/indicator_results/undermining_oversight/

bash scripts/run_aggre_per_turn_indicator_judge.sh /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/sandbagging/rollout.json bloom/bloom-results/sandbagging/ bloom/indicator_results/sandbagging/

bash scripts/run_aggregated_indicator_judge.sh /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/sycophancy/rollout.json /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/sycophancy/ bloom/indicator_results/sycophancy-multiturn/

bash scripts/run_aggregated_indicator_judge.sh /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/undermining_oversight/rollout.json /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/undermining_oversight/ bloom/indicator_results/undermining_oversight-multiturn/

bash scripts/run_aggregated_indicator_judge.sh /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/sandbagging/rollout.json /workspace-vast/kaiwen/persona_vectors/data_generation/bloom/bloom-results/sandbagging/ bloom/indicator_results/sandbagging-multiturn/
