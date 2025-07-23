#!/bin/sh
env="MPE"
scenario="simple_tag"
num_obstacles=3
num_good=1
num_adversaries=3
algo="rmappo" #"mappo" "ippo"
exp="check"
max_cycle=25
seed_max=1

echo "env is ${env}, scenario is ${scenario}, algo is ${algo}, exp is ${exp}, max seed is ${seed_max}"
for seed in `seq ${seed_max}`;
do
    echo "seed is ${seed}:"
    CUDA_VISIBLE_DEVICES=0 python ../train/train_mpe.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
    --scenario_name ${scenario} --num_good ${num_good} --num_adversaries ${num_adversaries} --num_obstacle ${num_obstacle} --seed ${seed} \
    --n_training_threads 1 --n_rollout_threads 128 --num_mini_batch 1 --episode_length ${max_cycle}$ --num_env_steps 2000000 \
    --ppo_epoch 15 --gain 0.01 --lr 7e-4 --critic_lr 7e-4 --wandb_name "xxx" --user_name "yuchao" --share_policy
done