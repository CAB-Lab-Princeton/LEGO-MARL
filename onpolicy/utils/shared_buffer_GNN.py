# shared_replay_buffer_gnn.py

import torch
import numpy as np
from onpolicy.utils.shared_buffer import SharedReplayBuffer
from onpolicy.utils.graph_util import GraphEncoder_spread_v2

class SharedReplayBuffer_GNN(SharedReplayBuffer):
    """
    Stores one torch_geometric.Data per (t,env,agent) in both
      - a 3D array self.graph_obs[t,env,agent]
      - a flat list self.graph_obs_flat[idx]
    so that feed_forward_graph_generator can index in O(1).
    """

    def __init__(self, args, num_agents, obs_space, cent_obs_space, act_space, device):
        super().__init__(args, num_agents, obs_space, cent_obs_space, act_space)
        self.device = device

        # 3D storage: (T+1) x n_envs x n_agents
        self.graph_obs = np.empty(
            (self.episode_length + 1, self.n_rollout_threads, self.num_agents),
            dtype=object
        )
        # flat storage for O(1) indexing
        total = (self.episode_length + 1) * self.n_rollout_threads * self.num_agents
        # self.graph_obs_flat = [None] * total

        # the single encoder instance
        self.graph_encoder = GraphEncoder_spread_v2(args, device)

    def encode_and_store(self, obs: np.ndarray, t: int):
        """
        Encodes one full block obs[t] of shape (n_envs, n_agents, obs_dim)
        and writes into both graph_obs[t,...] and graph_obs_flat.
        """
        T_env, N_ag, D = obs.shape  # here T_env = n_rollout_threads
        # flatten to (T_env * N_ag, D)
        flat_obs    = obs.reshape(T_env * N_ag, D)
        flat_tensor = torch.tensor(
            flat_obs, dtype=torch.float32, device=self.device
        )
        flat_graphs = self.graph_encoder.batch_encode(flat_tensor)  # list length = T_env*N_ag

        base = t * (T_env * N_ag)
        for i, g in enumerate(flat_graphs):
            # flat list
            # self.graph_obs_flat[base + i] = g
            # 3D array
            env_i   = i // N_ag
            agent_i = i %  N_ag
            self.graph_obs[t, env_i, agent_i] = g

    def insert(self,
               share_obs, obs,
               rnn_states_actor, rnn_states_critic,
               actions, action_log_probs,
               value_preds, rewards, masks,
               bad_masks=None, active_masks=None,
               available_actions=None):
        # 1) encode the *next* obs (t+1)
        self.encode_and_store(obs, self.step + 1)

        # 2) standard numeric bookkeeping
        super().insert(
            share_obs, obs,
            rnn_states_actor, rnn_states_critic,
            actions, action_log_probs,
            value_preds, rewards, masks,
            bad_masks, active_masks, available_actions
        )

    def chooseinsert(self,
                     share_obs, obs,
                     rnn_states_actor, rnn_states_critic,
                     actions, action_log_probs,
                     value_preds, rewards, masks,
                     bad_masks=None, active_masks=None,
                     available_actions=None):
        # encode at the *current* step
        self.encode_and_store(obs, self.step)
        super().chooseinsert(
            share_obs, obs,
            rnn_states_actor, rnn_states_critic,
            actions, action_log_probs,
            value_preds, rewards, masks,
            bad_masks, active_masks, available_actions
        )

    def after_update(self):
        # roll the last step graphs back to t=0
        self.graph_obs[0, ...] = self.graph_obs[-1, ...]
        # N_env, N_ag = self.n_rollout_threads, self.num_agents
        # for i in range(N_env * N_ag):
            # self.graph_obs_flat[i] = self.graph_obs_flat[-(N_env * N_ag) + i]
        super().after_update()

    def chooseafter_update(self):
        self.graph_obs[0, ...] = self.graph_obs[-1, ...]
        # N_env, N_ag = self.n_rollout_threads, self.num_agents
        # for i in range(N_env * N_ag):
            # self.graph_obs_flat[i] = self.graph_obs_flat[-(N_env * N_ag) + i]
        super().chooseafter_update()

    def feed_forward_generator(self, advantages,
                               num_mini_batch=None,
                               mini_batch_size=None):
        """
        Exactly as before, but *also* yield the flat indices* array.
        """
        ep_len, n_envs, n_ag = self.rewards.shape[:3]
        batch_size = ep_len * n_envs * n_ag

        if mini_batch_size is None:
            assert batch_size >= num_mini_batch
            mini_batch_size = batch_size // num_mini_batch

        rand = torch.randperm(batch_size).numpy()
        sampler = [
            rand[i * mini_batch_size:(i + 1) * mini_batch_size]
            for i in range(num_mini_batch)
        ]

        # flatten all numeric buffers
        share_obs = self.share_obs[:-1].reshape(-1, *self.share_obs.shape[3:])
        obs       = self.obs      [:-1].reshape(-1, *self.obs      .shape[3:])
        rnn_s     = self.rnn_states      [:-1].reshape(-1, *self.rnn_states     .shape[3:])
        rnn_sc    = self.rnn_states_critic[:-1].reshape(-1, *self.rnn_states_critic.shape[3:])
        actions   = self.actions.reshape(-1, self.actions.shape[-1])
        if self.available_actions is not None:
            avail = self.available_actions[:-1].reshape(-1, self.available_actions.shape[-1])
        else:
            avail = None
        vpred = self.value_preds[:-1].reshape(-1, 1)
        ret   = self.returns    [:-1].reshape(-1, 1)
        masks = self.masks      [:-1].reshape(-1, 1)
        amask = self.active_masks[:-1].reshape(-1, 1)
        oldlp = self.action_log_probs.reshape(-1, self.action_log_probs.shape[-1])
        advs = advantages.reshape(-1, 1)

        for indices in sampler:
            yield (
                indices,
                share_obs[indices],
                obs[indices],
                rnn_s[indices],
                rnn_sc[indices],
                actions[indices],
                vpred[indices],
                ret[indices],
                masks[indices],
                amask[indices],
                oldlp[indices],
                advs[indices],
                avail[indices] if avail is not None else None
            )

    def feed_forward_graph_generator(self, advantages,
                                     num_mini_batch=None,
                                     mini_batch_size=None):
        """
        Wrap the above: first element will be the graph_batch.
        """
        base_gen = self.feed_forward_generator(
            advantages, num_mini_batch, mini_batch_size
        )

        # prepare flat slice for t=0..T-1
        T, N, A = self.episode_length, self.n_rollout_threads, self.num_agents
        flat_graphs = self.graph_obs[:-1].reshape(T * N * A)
        
        for (indices, *batches) in base_gen:
            graph_batch = flat_graphs[indices].tolist()
            yield (graph_batch, *batches)
