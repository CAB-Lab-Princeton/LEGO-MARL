#!/bin/bash

# -------------------------
# Ablation script for leg-mappo on MPE (simple_spread)
# -------------------------

ENV="MPE"
SCENARIO="simple_spread"
RUNNER="train_mpe.py"
ALGO="leg-mappo"
NUM_AGENTS=3
NUM_LANDMARKS=3
DEVICE=1
SEED=1
WANDB_USER="xxx"
WANDB_PROJECT="xxx"

# 统一参数
COMMON_ARGS="--env_name $ENV \
--algorithm_name $ALGO \
--scenario_name $SCENARIO \
--num_agents $NUM_AGENTS \
--num_landmarks $NUM_LANDMARKS \
--seed $SEED \
--n_training_threads 1 \
--n_rollout_threads 128 \
--episode_length 25 \
--num_env_steps 5000000 \
--use_ReLU \
--gain 0.01 \
--use_eval \
--local_frame \
--hetero \
--layer_N 2 \
--wandb_name $WANDB_PROJECT \
--user_name $WANDB_USER \
--use_wandb"

# --------- no_gae ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name no_gae \
--lr 7e-4 \
--critic_lr 7e-4 \
--ppo_epoch 10 \
--num_mini_batch 1 \
--use_gae 

# --------- Low Entropy + More Stable ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name low_entropy \
--lr 2e-4 \
--critic_lr 2e-4 \
--ppo_epoch 20 \
--num_mini_batch 4 \
--entropy_coef 0.001 \
--use_popart \
--use_valuenorm

# --------- Linear Decay + Deeper Net ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name linear_decay_deepnet \
--lr 2e-4 \
--critic_lr 2e-4 \
--ppo_epoch 20 \
--num_mini_batch 4 \
--entropy_coef 0.001 \
--use_linear_lr_decay \
--hidden_size 128 \
--layer_N 3 \
--use_popart \
--use_valuenorm

# --------- clip_param_low --------------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name  clip_param_low \
--ppo_epoch 20 \
--clip_param 0.1 \
--num_mini_batch 4 \
--lr 7e-4 \
--critic_lr 7e-4 \

# ---------- gamma ------------------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name gamma_0995 \
--ppo_epoch 10 \
--num_mini_batch 1 \
--lr 7e-4 --critic_lr 7e-4 \
--gamma 0.995 \
--use_valuenorm True

# --------- no_gae ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name no_gae \
--lr 7e-4 \
--critic_lr 7e-4 \
--ppo_epoch 10 \
--num_mini_batch 1 \
--use_gae

# --------- Low Entropy + More Stable ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name low_entropy \
--lr 2e-4 \
--critic_lr 2e-4 \
--ppo_epoch 20 \
--num_mini_batch 4 \
--entropy_coef 0.001 \
--use_popart \
--use_valuenorm

# --------- Linear Decay + Deeper Net ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name linear_decay_deepnet \
--lr 2e-4 \
--critic_lr 2e-4 \
--ppo_epoch 20 \
--num_mini_batch 4 \
--entropy_coef 0.001 \
--use_linear_lr_decay \
--hidden_size 128 \
--layer_N 3 \
--use_popart \
--use_valuenorm

# --------- clip_param_low --------------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name clip_param_low \
--ppo_epoch 20 \
--clip_param 0.1 \
--num_mini_batch 4 \
--lr 7e-4 \
--critic_lr 7e-4

# ---------- gamma ------------------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name gamma_0995 \
--ppo_epoch 10 \
--num_mini_batch 1 \
--lr 7e-4 \
--critic_lr 7e-4 \
--gamma 0.995 \

# ---------- Larger Batch + Fewer Epochs ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name large_batch_few_epochs \
--ppo_epoch 5 \
--num_mini_batch 8 \
--lr 5e-4 \
--critic_lr 5e-4

# ---------- Smaller Batch + More Epochs ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name small_batch_more_epochs \
--ppo_epoch 30 \
--num_mini_batch 1 \
--lr 5e-4 \
--critic_lr 5e-4

# ---------- High Entropy ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name high_entropy \
--ppo_epoch 15 \
--num_mini_batch 4 \
--entropy_coef 0.05 \
--lr 5e-4 \
--critic_lr 5e-4

# ---------- No ValueNorm ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name no_valuenorm \
--ppo_epoch 15 \
--num_mini_batch 4 \
--use_valuenorm \
--lr 5e-4 \
--critic_lr 5e-4

# ---------- Wide Hidden Layer ----------
CUDA_VISIBLE_DEVICES=$DEVICE python ../train/$RUNNER \
$COMMON_ARGS \
--experiment_name wide_hidden_layer \
--hidden_size 256 \
--layer_N 2 \
--ppo_epoch 15 \
--num_mini_batch 4 \
--lr 5e-4 \
--critic_lr 5e-4