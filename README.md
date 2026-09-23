# Official repository for **LEGO** (IROS 2026): *Local-Canonicalization Equivariant Graph Neural Networks for Sample-Efficient and Generalizable Swarm Robot Control*.

LEGO-MAPPO — a **graph-neural-network MAPPO** for multi-agent reinforcement learning on the
[Multi-Agent Particle Environments (MPE)](https://github.com/openai/multiagent-particle-envs).
Each agent observes the world in its **own local frame** and the actor/critic are built on a
**heterogeneous graph** over agents, landmarks and obstacles, which makes the policy permutation-
and (approximately) rotation-aware and lets it generalize across team sizes.

This repository is a trimmed, self-contained release built on top of the
[on-policy / MAPPO](https://github.com/marlbenchmark/on-policy) codebase. It contains only what is
needed to **train**, **evaluate / render**, and **cross-validate** for the two tasks used in our
experiments:

| Task | Type | Description |
|------|------|-------------|
| `simple_spread` | cooperative | `N` agents cover `N` landmarks while avoiding collisions |
| `simple_tag`    | mixed (predator–prey) | adversaries (pursuers) chase good agents (evaders) among obstacles, with optional line-of-sight occlusion |

---

## Installation

```bash
# 1. Create an environment (Python 3.10 recommended)
conda create -n lego-marl python=3.10 -y
conda activate lego-marl

# 2. Install a PyTorch build that matches your CUDA version (see https://pytorch.org)
pip install torch==2.3.1

# 3. Install PyTorch Geometric (must match the torch/CUDA build)
pip install torch-geometric==2.5.3

# 4. Install the remaining dependencies and this package
pip install -r requirements.txt
pip install -e .
```

> Tested with `torch==2.3.1+cu121`, `torch-geometric==2.5.3`, Python 3.10.

---

## Repository layout

```
onpolicy/
├── config.py                       # all command-line arguments
├── algorithms/
│   ├── lego/                       # LEGO-MAPPO trainer / policy / actor-critic
│   │   ├── lego_trainer.py         #   cooperative (simple_spread)
│   │   ├── lego_trainer_tag.py     #   mixed coop/competitive (simple_tag)
│   │   └── algorithm/lego_policy.py, lego_policy_tag.py, lego_actor_critic.py
│   ├── cross_valid/                # LEGO-vs-baseline cross-validation
│   │   ├── cross_valid_policy.py, cross_valid_trainer.py
│   │   └── baseline_actor_critic.py   # MLP actor + graph-conv (permutation-invariant) critic
│   └── utils/                      # GNN layers, MLP/CNN/RNN blocks, distributions, popart …
├── envs/mpe/                       # MPE simulator + local-frame / heterogeneous wrappers
├── runner/shared/                  # training / evaluation loops
│   ├── base_runner.py, mpe_runner.py            # LEGO-MAPPO
│   └── mpe_runner_cross_valid.py                # cross-validation
└── scripts/
    ├── train/train_mpe.py          # train entry point
    ├── train/train_cross_valid.py  # cross-validation train entry point
    ├── eval/eval_mpe.py, eval/eval_cross_valid.py   # render / evaluate
    └── plot_rewards.py             # draw reward curves from training logs
scripts/                            # ready-to-run example shell scripts
results/                            # training outputs: logs, checkpoints, reward curves (git-ignored)
```

Ready-to-run wrappers live in [`scripts/`](scripts/). They are location-independent — each script
adds the repo root to `PYTHONPATH` and resolves paths relative to itself, so you can launch them
from anywhere (e.g. `bash ./scripts/train_spread.sh` from the repo root) without `pip install`:

| Script | What it does |
|--------|--------------|
| `train_spread.sh` / `eval_spread.sh` | train / render LEGO-MAPPO on `simple_spread` |
| `train_tag.sh` / `eval_tag.sh` | train / render LEGO-MAPPO on `simple_tag` |
| `cross_valid_tag.sh` / `eval_cross_valid.sh` | run / render the LEGO-vs-baseline cross-validation |

---

## Training

### Cooperative navigation (`simple_spread`)

```bash
python ./onpolicy/scripts/train/train_mpe.py \
    --env_name MPE --algorithm_name lego-mappo --experiment_name spread \
    --scenario_name simple_spread --num_agents 3 --num_landmarks 3 --seed 1 \
    --n_rollout_threads 128 --episode_length 25 --num_env_steps 5000000 \
    --ppo_epoch 10 --lr 7e-4 --critic_lr 7e-4 --gain 0.01 --use_ReLU \
    --use_eval --use_wandb False \
    --local_frame --hetero --use_feature_normalization
```

### Predator–prey (`simple_tag`)

```bash
python ./onpolicy/scripts/train/train_mpe.py \
    --env_name MPE --algorithm_name lego-mappo --experiment_name tag \
    --scenario_name simple_tag --num_good 2 --num_adversaries 3 --obstacles 2 --seed 1 \
    --n_rollout_threads 128 --episode_length 100 --num_env_steps 10000000 \
    --ppo_epoch 10 --lr 7e-4 --critic_lr 7e-4 --gain 0.01 --use_ReLU \
    --use_eval --use_wandb False \
    --local_frame --hetero --use_feature_normalization --action_bound --occlusion
```

Models and TensorBoard logs are written under
`results/MPE/<scenario>/<algorithm>/run<k>/` at the repo root. Each example
training script (`train_spread.sh`, `train_tag.sh`, `cross_valid_tag.sh`) also generates a reward
curve automatically when training finishes — see [Reward curves](#reward-curves).

### Key arguments

| Flag | Meaning |
|------|---------|
| `--local_frame` | observe the world in each agent's own local reference frame |
| `--hetero` | use the heterogeneous-graph actor/critic and replay buffer |
| `--action_bound` | squash continuous actions to `[-1, 1]` with `tanh` |
| `--occlusion` | (`simple_tag`) obstacles block line of sight |
| `--num_good`, `--num_adversaries`, `--obstacles` | (`simple_tag`) team / obstacle counts |
| `--num_agents`, `--num_landmarks` | (`simple_spread`) agent / landmark counts |
| `--gnn_type {GAT,GCN,Graphomer}`, `--heads`, `--pooling` | GNN architecture options |
| `--use_wandb False` | log to TensorBoard instead of Weights & Biases |

See [`onpolicy/config.py`](onpolicy/config.py) for the full list.

---

## Evaluation & rendering

Render a trained policy and save GIFs (`simple_tag` example — see [`scripts/eval_tag.sh`](scripts/eval_tag.sh)):

```bash
python ./onpolicy/scripts/eval/eval_mpe.py \
    --env_name MPE --algorithm_name lego-mappo --experiment_name tag \
    --scenario_name simple_tag --num_good 2 --num_adversaries 3 --num_obstacles 2 --seed 1 \
    --n_rollout_threads 1 --use_render --save_gifs --render_episodes 5 --episode_length 25 \
    --use_wandb False --model_dir run1/models \
    --local_frame --hetero --use_feature_normalization --action_bound --occlusion --use_ReLU
```

`--model_dir` is resolved relative to the experiment's results folder and must contain the saved
checkpoints (`actor_good.pt` / `actor_adversary.pt` for `simple_tag`, `actor.pt` for
`simple_spread`). Rendering requires `--n_rollout_threads 1`; GIFs are written to a `gifs/`
subfolder.

---

## Reward curves

Each example training script automatically calls
[`onpolicy/scripts/plot_rewards.py`](onpolicy/scripts/plot_rewards.py) when training finishes, and
saves the reward curve **into the same results folder** as the run
(`results/MPE/<scenario>/<algorithm>/average_episode_rewards_curve.png`). If
several seeds/runs share that experiment folder, the curve shows their mean ± std.

You can also run it manually on any results folder:

```bash
python ./onpolicy/scripts/plot_rewards.py \
    --result_dir results/MPE/simple_tag/lego-mappo \
    --tag average_episode_rewards        # any logged scalar; this is the default
```

It reads the `summary.json` files exported at the end of training (no TensorBoard needed). For an
interactive view of every logged scalar, you can still use TensorBoard:

```bash
tensorboard --logdir results/MPE/simple_tag/lego-mappo
```

---

## Cross-validation (LEGO vs. baseline)

`simple_tag` only. One team is controlled by LEGO-MAPPO and the other by a baseline policy
(an MLP actor with a graph-convolution, permutation-invariant critic), so you can measure how each
method performs against the other:

- `--cross_valid forward` — LEGO controls the **adversaries**, baseline controls the **good** team
- `--cross_valid backward` — baseline controls the **adversaries**, LEGO controls the **good** team

```bash
python ./onpolicy/scripts/train/train_cross_valid.py \
    --env_name MPE --algorithm_name lego-mappo --experiment_name cross_valid \
    --scenario_name simple_tag --num_good 2 --num_adversaries 3 --obstacles 2 --seed 1 \
    --n_rollout_threads 128 --episode_length 100 --num_env_steps 5000000 \
    --ppo_epoch 10 --lr 7e-4 --critic_lr 7e-4 --gain 0.01 --use_ReLU \
    --use_eval --use_wandb False \
    --local_frame --hetero --use_feature_normalization --action_bound --occlusion \
    --cross_valid forward
```

See [`scripts/cross_valid_tag.sh`](scripts/cross_valid_tag.sh) to run both directions, and
[`scripts/eval_cross_valid.sh`](scripts/eval_cross_valid.sh) to render a cross-validation rollout.

---

## Acknowledgements

Built on the [on-policy (MAPPO)](https://github.com/marlbenchmark/on-policy) framework and the
[multi-agent particle environments](https://github.com/openai/multiagent-particle-envs).

## License

Released under the MIT License — see [LICENSE](LICENSE).

## Cite this work
```bibtex
@article{wang2025lego,
  title   = {Local-Canonicalization Equivariant Graph Neural Networks for Sample-Efficient and Generalizable Swarm Robot Control},
  author  = {Wang, Keqin and Zhong, Tao and Chang, David and Allen-Blanchette, Christine},
  journal = {arXiv preprint arXiv:2509.14431},
  year    = {2025}
}
