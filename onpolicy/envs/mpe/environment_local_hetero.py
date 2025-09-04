import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .multi_discrete import MultiDiscrete
from .environment import MultiAgentEnv

# ################# E(2) ##########################
# def get_local_frame(vel, vel_norm, com, eps=1e-8):
#     """
#     Returns x_hat, y_hat for the local frame.
#     y_hat is flipped if com projects negative on y.
#     """
#     if vel_norm < eps:
#         return np.array([1.0, 0.0]), np.array([0.0, 1.0])  # arbitrary axes

#     x_hat = vel / (vel_norm + eps)
#     y_hat = np.array([-x_hat[1], x_hat[0]])
#     com_y = np.dot(com, y_hat)
#     if com_y < 0:
#         y_hat = -y_hat
#     return x_hat, y_hat

# def project_to_local(rel_pos, x_hat, y_hat):
#     """
#     Projects rel_pos into the local frame defined by x_hat, y_hat.
#     """
#     x = np.dot(rel_pos, x_hat)
#     y = np.dot(rel_pos, y_hat)
#     return np.stack([x, y], axis=1)

# def project_to_global(action_local, vel_global, com=None, eps=1e-8):
#     v_norm = np.linalg.norm(vel_global)
#     if v_norm < eps:
#         return action_local
#     # Compute local frame axes
#     x_hat = vel_global / v_norm
#     y_hat = np.array([-x_hat[1], x_hat[0]])
#     if com is not None:
#         com_y = np.dot(com, y_hat)
#         if com_y < 0:
#             y_hat = -y_hat
#     # Compose rotation matrix from local to global
#     R = np.stack([x_hat, y_hat], axis=1)  # shape (2,2)
#     return action_local @ R.T

 ##################### SE(2) ##########################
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
        
        # calculate the COM
        com = np.mean(raw[2*D:2*D+D*self.n_agents].reshape(self.n_agents,-1), axis=0)
        
        # 1) self vel → local + id=1
        vel   = raw[:D]
        speed = np.linalg.norm(vel)
        vel2d = np.array([speed, 0.], dtype=raw.dtype)
        vel_feat = vel2d[np.newaxis,:]
        # x_hat, y_hat = get_local_frame(vel, speed, com)

        # 2) landmarks → project + id=0
        base    = 2 * D
        lm_flat = raw[base : base + 2*self.n_landmarks]
        lm_rel  = lm_flat.reshape(self.n_landmarks, 2)
        lm_feat  = project_to_local(vel, speed, lm_rel)
        # lm_feat  = project_to_local(lm_rel, x_hat, y_hat)

        # 3) other agents → project + id=1
        start      = base + 2*self.n_landmarks
        other_flat = raw[start : start + 2*self.n_other]
        other_rel  = other_flat.reshape(self.n_other, 2)
        other_feat  = project_to_local(vel, speed, other_rel)
        # other_feat = project_to_local(other_rel, x_hat, y_hat)

        # 4) concat final obs
        obs = np.concatenate([vel_feat, lm_feat, other_feat], axis=0) # the size is [n_agent+n_landmark, 2]
     
        return obs

    def step(self, action_n_local):
        
        action_n_global = []
        # com = []
        # for agent in self.world.policy_agents:
        #     com.append(agent.state.p_pos)
        # com = np.mean(np.stack(com, axis=0), axis=0)

        for agent, local_act in zip(self.world.policy_agents, action_n_local):
            D = self.dim_p
            C = getattr(self.world, 'dim_c', 0)

            u_local = local_act[:D] if agent.movable else None
            c_local = local_act[D:D+C] if (C and not agent.silent) else None
            
            if u_local is not None:
                u_global = project_to_global(u_local, agent.state.p_vel)
                # u_global = project_to_global(u_local, agent.state.p_vel, com)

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


class MultiAgentEnv_local_hetero_tag_occlusion(MultiAgentEnv):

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
        self.landmark_size = world.landmarks[0].size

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
    
    def _mask_by_flags(self, X: np.ndarray, flags: np.ndarray) -> np.ndarray:
        """Zero rows of X where flags==True. X: (M,2); flags: (M,)"""
        if X.size == 0:
            return X
        Y = X.copy()
        Y[flags] = 0.0
        return Y

    def _occluded_flags(self, lm_rel: np.ndarray, tgt_rel: np.ndarray,
                    eps: float = 1e-6) -> np.ndarray:
        """
        Returns (M,) booleans: each target row in tgt_rel is occluded by ANY landmark
        in lm_rel. Ego is at origin. All circles share radius self.landmark_size.
        lm_rel: (K,2), tgt_rel: (M,2)
        """
        K = lm_rel.shape[0]
        M = tgt_rel.shape[0]
        if K == 0 or M == 0:
            return np.zeros((M,), dtype=bool)

        C = lm_rel.astype(np.float64)   # (K,2)
        S = tgt_rel.astype(np.float64)  # (M,2)

        len2 = np.sum(S * S, axis=1)    # (M,)
        safe = len2 > eps
        if not np.any(safe):
            return np.zeros((M,), dtype=bool)

        S_safe = S[safe]                # (Ms,2)
        len2s  = len2[safe]             # (Ms,)

        # Projection of each center onto each segment (0 -> S_j)
        t = (C @ S_safe.T) / (len2s[None, :])   # (K, Ms)
        t = np.clip(t, 0.0, 1.0)

        # Closest points and distances
        P  = t[..., None] * S_safe[None, :, :]         # (K, Ms, 2)
        d2 = np.sum((P - C[:, None, :])**2, axis=-1)   # (K, Ms)

        r = self.landmark_size + 1e-3  # small inflation to reduce grazing flicker
        r2 = r * r                     # scalar
        occ_safe = np.any(d2 <= r2, axis=0)            # (Ms,)

        flags = np.zeros((M,), dtype=bool)
        flags[np.nonzero(safe)[0]] = occ_safe
        return flags
        
    def _get_obs(self, agent):
        raw = super()._get_obs(agent)
        D   = self.dim_p

        # 1) self vel → local (use your existing projection convention)
        vel   = raw[:D]                              # (2,)
        speed = np.linalg.norm(vel)
        vel2d = np.array([speed, 0.0], dtype=raw.dtype)  # your choice
        vel_feat = vel2d[np.newaxis, :]              # (1,2)

        # 2) landmarks (relative positions, then project)
        base    = 2 * D
        lm_flat = raw[base : base + 2*self.n_landmarks]
        lm_rel  = lm_flat.reshape(self.n_landmarks, 2)       # still in ego-translation frame
        lm_feat = project_to_local(vel, speed, lm_rel)       # (K,2)

        # 3) other agents (positions) + good velocities (final block)
        if agent.adversary:
            # P: current adversary, sees all adversaries (P) and goods (G)
            start = base + 2*self.n_landmarks

            # adversaries (positions) except self
            other_adv_rel = raw[start : start + 2*(self.n_adversaries-1)].reshape(self.n_adversaries-1, 2)
            other_adversary_feat = project_to_local(vel, speed, other_adv_rel)  # no occlusion within P

            start += 2*(self.n_adversaries-1)

            # goods (positions) — subject to occlusion by landmarks
            goods_pos_rel = raw[start : start + 2*self.n_good].reshape(self.n_good, 2)
            occ_goods = self._occluded_flags(lm_rel, goods_pos_rel)
            goods_pos_rel_masked = self._mask_by_flags(goods_pos_rel, occ_goods)
            other_good_feat = project_to_local(vel, speed, goods_pos_rel_masked)

            start += 2*self.n_good

            # goods (velocities) — zero out using the SAME occlusion flags
            goods_vel = raw[start : start + 2*self.n_good].reshape(self.n_good, 2)
            goods_vel_masked = self._mask_by_flags(goods_vel, occ_goods)
            good_feat = project_to_local(vel, speed, goods_vel_masked)

        else:
            # G: current good, sees all adversaries (P) and other goods (G\self)
            start = base + 2*self.n_landmarks

            # adversaries (positions) — subject to occlusion
            adv_pos_rel = raw[start : start + 2*self.n_adversaries].reshape(self.n_adversaries, 2)
            occ_adv = self._occluded_flags(lm_rel, adv_pos_rel)
            adv_pos_rel_masked = self._mask_by_flags(adv_pos_rel, occ_adv)
            other_adversary_feat = project_to_local(vel, speed, adv_pos_rel_masked)

            start += 2*self.n_adversaries

            # other goods (positions) — always visible within team
            other_goods_pos_rel = raw[start : start + 2*(self.n_good-1)].reshape(self.n_good-1, 2)
            other_good_feat = project_to_local(vel, speed, other_goods_pos_rel)

            start += 2*(self.n_good-1)

            # good velocities (including self at the end) — leave as is
            good_vel = raw[start : start + 2*self.n_good].reshape(self.n_good, 2)
            good_feat = project_to_local(vel, speed, good_vel)

        parts = [vel_feat, lm_feat, other_adversary_feat, other_good_feat, good_feat]


        obs = np.concatenate(parts, axis=0).astype(np.float32)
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
