import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
import numpy as np
from .multi_discrete import MultiDiscrete
from .environment import MultiAgentEnv
# update bounds to center around agent
cam_range = 2

def project_to_local(vel, vel_norm, rel_pos, eps=1e-8):
    """
    Projects relative positions into the frame aligned with vel.

    vel:     (2,)               numpy array
    rel_pos: (n_neighbors, 2)   numpy array
    returns: (n_neighbors, 2)   numpy array
    """
    if vel_norm < eps:
        return rel_pos
    # compute speed norm and its reciprocal
    inv_norm = 1.0 / (vel_norm + eps)
    # projection onto x-axis (dot product)
    x = np.dot(rel_pos, vel) * inv_norm          # shape (n_neighbors,)
    # projection onto y-axis via perp-dot
    y = (-rel_pos[:, 0] * vel[1] + rel_pos[:, 1] * vel[0]) * inv_norm
    # stack coordinates
    return np.stack([x, y], axis=1)

def project_to_global(action_local, vel_global, eps=1e-8):
    """
    Rotate a local-frame 2D vector (or batch of them) into the global frame,
    using the agent’s heading vel_global.

    action_local: (2,) or (n,2) numpy array
    vel_global:   (2,)            numpy array
    returns: same shape as action_local
    """
    # 1) heading norm
    v_norm = np.linalg.norm(vel_global)
    if v_norm < eps:
        # no clear heading → no rotation
        return action_local

    # 2) unit heading
    v_hat = vel_global / v_norm

    # 3) build rotation matrix
    R = np.array([
        [ v_hat[0], -v_hat[1] ],
        [ v_hat[1],  v_hat[0] ]
    ])

    # 4) rotate local vector(s) into global
    return action_local @ R.T

# environment for all agents in the multiagent world
# currently code assumes that no agents will be created/destroyed at runtime!
class MultiAgentEnv_local(MultiAgentEnv):
    """
    MultiAgentEnv_local wraps the original MultiAgentEnv and projects all relative
    position observations (landmarks and other agents) into the local frame defined
    by each agent's velocity. Final observation per agent is:
    [self_vel, landmark_rel_positions_in_local, other_agent_rel_positions_in_local]
    """
    metadata = {
        'render.modes': ['human', 'rgb_array']
    }
   
    def __init__(self, world, reset_callback=None, reward_callback=None,
                 observation_callback=None, info_callback=None,
                 done_callback=None, post_step_callback=None,
                 shared_viewer=True, discrete_action=True):
        # initialize base environment
        super().__init__(world, reset_callback, reward_callback,
                         observation_callback, info_callback,
                         done_callback, post_step_callback,
                         shared_viewer, discrete_action)
        
        # re-configure observation spaces to match [vel + projected landmarks + projected agents]
        self.n_landmarks = len(self.world.landmarks)
        self.n_agents = len(self.world.policy_agents)
        obs_dim = self.world.dim_p + 2 * self.n_landmarks + 2 * (self.n_agents - 1)
        
        self.observation_space = [spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        ) for _ in range(self.n)]
        # shared observation space: concatenated per-agent
        self.share_observation_space = [spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim * self.n,), dtype=np.float32
        ) for _ in range(self.n)]
    
    def _get_obs(self, agent):
        # get original obs: [vel, pos, lm_rel, other_rel, comm]
        raw = super()._get_obs(agent)
        dim_p = self.world.dim_p
        # self velocity
        vel = raw[:dim_p]
        vel_norm = np.linalg.norm(vel)
        vel_local = np.array([vel_norm,0])
        # skip self position
        idx = 2 * dim_p
        # landmarks relative positions
        lm_flat = raw[idx: idx + 2 * self.n_landmarks]
        lm_rel = lm_flat.reshape(self.n_landmarks, 2)
        # other agents relative positions
        idx2 = idx + 2 * self.n_landmarks
        n_other = self.n_agents - 1
        other_flat = raw[idx2: idx2 + 2 * n_other]
        other_rel = other_flat.reshape(n_other, 2)
        # project into local frame
        lm_local = project_to_local(vel, vel_norm, lm_rel)
        other_local = project_to_local(vel, vel_norm, other_rel)
        # concat final observation
        obs_final = np.concatenate([
            vel_local,
            other_local.flatten(),
            lm_local.flatten()
        ], axis=0)
        # The new observation: [vel_local, other_agent_local, lm_local]
        return obs_final
    
    def step(self, action_n_local):
        """
        Converts an array of per-agent local-frame actions back to global-frame,
        then steps the base environment.
        Returns next local obs, rewards, dones, infos.
        """
        action_n_global = []
        for agent, local_act in zip(self.world.policy_agents, action_n_local):
            dim_p = self.world.dim_p
            dim_c = getattr(self.world, 'dim_c', 0)
            u_local = local_act[:dim_p] if agent.movable else None
            c_local = local_act[dim_p: dim_p+dim_c] if not agent.silent else None
            if u_local is not None:
                u_global = project_to_global(u_local, agent.state.p_vel)
            # reassemble action vector
            if u_local is not None and c_local is not None:
                act_global = np.concatenate([u_global, c_local], axis=-1)
            elif u_local is not None:
                act_global = u_global
            else:
                act_global = c_local
            action_n_global.append(act_global)
        # step through base class (uses our _get_obs for next obs)
        return super().step(action_n_global)
