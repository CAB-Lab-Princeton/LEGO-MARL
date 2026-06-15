#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT:$PYTHONPATH"
# Cross-validate LEGO-MAPPO against the baseline policy on simple_tag.
#   forward  : LEGO controls the adversary team, baseline controls the good team
#   backward : baseline controls the adversary team, LEGO controls the good team
# Run both directions to measure how each method fares against the other.

for mode in forward backward
do
  echo "=== cross-validation mode: $mode ==="
  CUDA_VISIBLE_DEVICES=0 python "$ROOT/onpolicy/scripts/train/train_cross_valid.py" \
      --env_name MPE \
      --algorithm_name lego-mappo \
      --experiment_name cross_valid \
      --scenario_name simple_tag \
      --num_good 2 \
      --num_adversaries 3 \
      --obstacles 2 \
      --seed 1 \
      --n_training_threads 1 \
      --n_rollout_threads 128 \
      --num_mini_batch 1 \
      --episode_length 100 \
      --num_env_steps 5000000 \
      --ppo_epoch 10 \
      --use_ReLU \
      --gain 0.01 \
      --lr 7e-4 \
      --critic_lr 7e-4 \
      --use_wandb False \
      --use_eval \
      --action_bound \
      --use_feature_normalization \
      --occlusion \
      --hetero \
      --local_frame \
      --cross_valid $mode
done

# Generate the reward curve for each cross-validation mode into the results folder.
for mode in forward backward
do
  python "$ROOT/onpolicy/scripts/plot_rewards.py" \
      --result_dir "$ROOT/results/MPE/simple_tag/lego-cross-valid/cross_valid_$mode"
done
