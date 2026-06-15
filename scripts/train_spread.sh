#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT:$PYTHONPATH"
# Train LEGO-MAPPO on the cooperative navigation task (simple_spread).
# 3 agents must cover 3 landmarks while avoiding collisions.

CUDA_VISIBLE_DEVICES=0 python "$ROOT/onpolicy/scripts/train/train_mpe.py" \
    --env_name MPE \
    --algorithm_name lego-mappo \
    --experiment_name spread \
    --scenario_name simple_spread \
    --num_agents 3 \
    --num_landmarks 3 \
    --seed 1 \
    --n_training_threads 1 \
    --n_rollout_threads 128 \
    --num_mini_batch 1 \
    --episode_length 25 \
    --num_env_steps 5000000 \
    --ppo_epoch 10 \
    --use_ReLU \
    --gain 0.01 \
    --lr 7e-4 \
    --critic_lr 7e-4 \
    --use_wandb False \
    --use_eval \
    --local_frame \
    --hetero \
    --use_feature_normalization

# Generate the reward curve (mean +/- std over runs) into the results folder.
python "$ROOT/onpolicy/scripts/plot_rewards.py" \
    --result_dir "$ROOT/results/MPE/simple_spread/lego-mappo/spread"
