import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .multi_discrete import MultiDiscrete
from .environment import MultiAgentEnv

def project_to_local(vel, vel_norm, rel_pos, eps=1e-8):
    if vel_norm < eps:
        return rel_pos
    inv = 1.0 / (vel_norm + eps)
    x = np.dot(rel_pos, vel) * inv
    y = (-rel_pos[:,0] * vel[1] + rel_pos[:,1] * vel[0]) * inv
    return np.stack([x, y], axis=1)

def project_to_global(action_local, vel_global, eps=1e-8):
    v_norm = np.linalg.norm(vel_global)
    if v_norm < eps:
        return action_local
    v_hat = vel_global / v_norm
    R = np.array([[ v_hat[0], -v_hat[1]],
                  [ v_hat[1],  v_hat[0]]])
    return action_local @ R.T

class MultiAgentEnv_local_teamid(MultiAgentEnv):
    """
    Obs per agent:
      [ self_vel_local(2) + id=1,
        (lm_x, lm_y, id=0) for each landmark,
        (ag_x, ag_y, id=1) for each OTHER agent ]
    """
    metadata = {'render.modes': ['human', 'rgb_array']}

    def __init__(self, world,
                 reset_callback=None,
                 reward_callback=None,
                 observation_callback=None,
                 info_callback=None,
                 done_callback=None,
                 post_step_callback=None,
                 shared_viewer=True,
                 discrete_action=True):
        super().__init__(world,
                         reset_callback, reward_callback,
                         observation_callback, info_callback,
                         done_callback, post_step_callback,
                         shared_viewer, discrete_action)

        self.n_landmarks = len(world.landmarks)
        self.n_agents    = len(world.policy_agents)
        self.dim_p       = world.dim_p
        self.n_other     = self.n_agents - 1

        # precomputed ID‐columns
        self._lm_ids    = np.zeros((self.n_landmarks, 1), dtype=np.float32)
        self._other_ids = np.ones ((self.n_other,      1), dtype=np.float32)

        # obs_dim = (2+1) + 3*M + 3*(N-1)
        obs_dim = (self.dim_p + 1) \
                  + 3 * self.n_landmarks \
                  + 3 * self.n_other

        self.observation_space = [
            spaces.Box(-np.inf, np.inf, (obs_dim,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]
        self.share_observation_space = [
            spaces.Box(-np.inf, np.inf, (obs_dim*self.n_agents,), dtype=np.float32)
            for _ in range(self.n_agents)
        ]

    def _get_obs(self, agent):
        raw = super()._get_obs(agent)
        D   = self.dim_p

        # 1) self vel → local + id=1
        vel   = raw[:D]
        speed = np.linalg.norm(vel)
        vel2d = np.array([speed, 0.], dtype=raw.dtype)
        vel_feat = np.concatenate([vel2d, np.array([1.], dtype=raw.dtype)], axis=0)

        # 2) landmarks → project + id=0
        base    = 2 * D
        lm_flat = raw[base : base + 2*self.n_landmarks]
        lm_rel  = lm_flat.reshape(self.n_landmarks, 2)
        lm_loc  = project_to_local(vel, speed, lm_rel)
        lm_feat = np.concatenate([lm_loc, self._lm_ids], axis=1)
        lm_flat = lm_feat.reshape(-1)

        # 3) other agents → project + id=1
        start      = base + 2*self.n_landmarks
        other_flat = raw[start : start + 2*self.n_other]
        other_rel  = other_flat.reshape(self.n_other, 2)
        other_loc  = project_to_local(vel, speed, other_rel)
        other_feat = np.concatenate([other_loc, self._other_ids], axis=1)
        other_flat = other_feat.reshape(-1)

        # 4) concat final obs
        obs = np.concatenate([vel_feat, lm_flat, other_flat], axis=0)
     
        return obs

    def step(self, action_n_local):
        action_n_global = []
        for agent, local_act in zip(self.world.policy_agents, action_n_local):
            D = self.dim_p
            C = getattr(self.world, 'dim_c', 0)

            u_local = local_act[:D] if agent.movable else None
            c_local = local_act[D:D+C] if (C and not agent.silent) else None

            if u_local is not None:
                u_global = project_to_global(u_local, agent.state.p_vel)

            if u_local is not None and c_local is not None:
                act_global = np.concatenate([u_global, c_local], axis=-1)
            elif u_local is not None:
                act_global = u_global
            else:
                act_global = c_local

            action_n_global.append(act_global)

        return super().step(action_n_global)
