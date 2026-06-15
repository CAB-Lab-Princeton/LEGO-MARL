#!/bin/bash
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT:$PYTHONPATH"
# Render / evaluate a trained LEGO-MAPPO policy on simple_spread and save GIFs.
# Set --model_dir to the folder holding the saved checkpoint (actor.pt). It is
# resolved relative to
# onpolicy/scripts/results/<env>/<scenario>/<algo>/<experiment_name>/.
# Rendering requires a single rollout thread.

CUDA_VISIBLE_DEVICES=0 python "$ROOT/onpolicy/scripts/eval/eval_mpe.py" \
    --env_name MPE \
    --algorithm_name lego-mappo \
    --experiment_name spread \
    --scenario_name simple_spread \
    --num_agents 3 \
    --num_landmarks 3 \
    --seed 1 \
    --n_training_threads 1 \
    --n_rollout_threads 1 \
    --use_render \
    --save_gifs \
    --episode_length 25 \
    --render_episodes 5 \
    --use_wandb False \
    --model_dir run1/models \
    --use_feature_normalization \
    --hetero \
    --local_frame \
    --use_ReLU
