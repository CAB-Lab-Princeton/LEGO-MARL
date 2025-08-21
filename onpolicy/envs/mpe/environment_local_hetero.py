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

class MultiAgentEnv_local_hetero(MultiAgentEnv):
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

        # obs_dim = (2+1) + 2*M + 2*(N-1)
        obs_dim = (self.dim_p ) \
                  + 2 * self.n_landmarks \
                  + 2 * self.n_other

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
        vel_feat = vel2d[np.newaxis,:]

        # 2) landmarks → project + id=0
        base    = 2 * D
        lm_flat = raw[base : base + 2*self.n_landmarks]
        lm_rel  = lm_flat.reshape(self.n_landmarks, 2)
        lm_feat  = project_to_local(vel, speed, lm_rel)

        # 3) other agents → project + id=1
        start      = base + 2*self.n_landmarks
        other_flat = raw[start : start + 2*self.n_other]
        other_rel  = other_flat.reshape(self.n_other, 2)
        other_feat  = project_to_local(vel, speed, other_rel)

        # 4) concat final obs
        obs = np.concatenate([vel_feat, lm_feat, other_feat], axis=0) # the size is [n_agent+n_landmark, 2]
     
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


class MultiAgentEnv_local_hetero_tag(MultiAgentEnv):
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
        self.n_good    = world.num_good
        self.n_adversaries = world.num_adversaries
        self.n_agents    = len(world.policy_agents)
        self.dim_p       = world.dim_p
        self.n_other     = self.n_agents - 1

        # obs_dim = (2+1) + 2*M + 2*(N-1)
        obs_dim = self.dim_p \
                  + 2 * self.n_landmarks \
                  + 2 * self.n_other \
                  + 2 * self.n_good   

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
        vel_feat = vel2d[np.newaxis,:]
        # print("vel_feat", vel_feat.shape)
        
        # 2) landmarks → project + id=0
        base    = 2 * D
        lm_flat = raw[base : base + 2*self.n_landmarks]
        lm_rel  = lm_flat.reshape(self.n_landmarks, 2)
        lm_feat  = project_to_local(vel, speed, lm_rel)
        # print("lm_feat", lm_feat.shape)
        
        # 3) other agents_pos → project + id=1
        start      = base + 2*self.n_landmarks
        other_flat = raw[start : start + 2*self.n_other]
        other_rel  = other_flat.reshape(self.n_other, 2)
        other_feat  = project_to_local(vel, speed, other_rel)
        # print("other_feat", other_feat.shape)
        
        # 4) good agents_vel → project + id=1
        start      = start + 2*self.n_other
        good_flat = raw[start : start + 2*self.n_good]
        good_rel  = good_flat.reshape(self.n_good, 2)
        good_feat  = project_to_local(vel, speed, good_rel)
        # print("good_feat", good_feat.shape)
        
        # 5) concat final obs
        obs = np.concatenate([vel_feat, lm_feat, other_feat, good_feat], axis=0) # the size is [n_agent+n_landmark, 2]
        # print(obs.shape)
        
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
