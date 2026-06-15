#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT:$PYTHONPATH"
# Render / evaluate a cross-validation rollout (LEGO vs. baseline) on simple_tag.
# Use the same --cross_valid mode and --model_dir that produced the checkpoints.

CUDA_VISIBLE_DEVICES=0 python "$ROOT/onpolicy/scripts/eval/eval_cross_valid.py" \
    --env_name MPE \
    --algorithm_name lego-mappo \
    --experiment_name cross_valid \
    --scenario_name simple_tag \
    --num_good 2 \
    --num_adversaries 3 \
    --obstacles 2 \
    --seed 1 \
    --n_training_threads 1 \
    --n_rollout_threads 1 \
    --use_render \
    --save_gifs \
    --episode_length 25 \
    --render_episodes 5 \
    --use_wandb False \
    --model_dir run1/models \
    --action_bound \
    --use_feature_normalization \
    --occlusion \
    --hetero \
    --local_frame \
    --use_ReLU \
    --cross_valid forward
