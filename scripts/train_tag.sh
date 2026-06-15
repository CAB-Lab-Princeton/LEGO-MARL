#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT:$PYTHONPATH"
# Train LEGO-MAPPO on the predator-prey task (simple_tag).
# 3 adversaries (pursuers) chase 2 good agents (evaders) among 2 obstacles.
# --occlusion enables line-of-sight occlusion by obstacles.
# --action_bound squashes actions to [-1, 1] with tanh.

CUDA_VISIBLE_DEVICES=0 python "$ROOT/onpolicy/scripts/train/train_mpe.py" \
    --env_name MPE \
    --algorithm_name lego-mappo \
    --experiment_name trajectory \
    --scenario_name simple_tag \
    --num_good 2 \
    --num_adversaries 3 \
    --obstacles 2 \
    --seed 1 \
    --n_training_threads 1 \
    --n_rollout_threads 128 \
    --num_mini_batch 1 \
    --episode_length 100 \
    --num_env_steps 10000000 \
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
    --local_frame

# Generate the reward curve (mean +/- std over runs) into the results folder.
python "$ROOT/onpolicy/scripts/plot_rewards.py" \
    --result_dir "$ROOT/results/MPE/simple_tag/lego-mappo/trajectory"
