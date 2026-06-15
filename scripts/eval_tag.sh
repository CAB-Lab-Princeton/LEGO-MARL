#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT:$PYTHONPATH"
# Render / evaluate a trained LEGO-MAPPO policy on simple_tag and save GIFs.
# Set --model_dir to the folder that holds the saved checkpoints
# (actor_good.pt / actor_adversary.pt / ...). It is resolved relative to
# onpolicy/scripts/results/<env>/<scenario>/<algo>/<experiment_name>/.
# Rendering requires a single rollout thread.

CUDA_VISIBLE_DEVICES=0 python "$ROOT/onpolicy/scripts/eval/eval_mpe.py" \
    --env_name MPE \
    --algorithm_name lego-mappo \
    --experiment_name trajectory \
    --scenario_name simple_tag \
    --num_good 2 \
    --num_adversaries 3 \
    --num_obstacles 2 \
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
    --use_ReLU
