import torch
from onpolicy.algorithms.lego.algorithm.lego_actor_critic import Actor as LEGO_Actor, Critic as LEGO_Critic
from onpolicy.algorithms.cross_valid.baseline_actor_critic import R_Actor as Baseline_Actor, R_Critic as Baseline_Critic
from onpolicy.utils.util import update_linear_schedule
from onpolicy.algorithms.utils.util import check


class CrossValidPolicy:
    """
    Cross-validation Policy for simple_tag.
    Uses one algorithm (LEGO or baseline) for adversary team and another for good team.
    
    :param args: (argparse.Namespace) arguments containing relevant model, policy, and env information.
    :param obs_space: (gym.Space) observation space (per agent, flat).
    :param cent_obs_space: (gym.Space) centralized observation space.
    :param act_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    
    cross_valid modes:
      - "forward":  LEGO controls adversary, baseline controls good
      - "backward": baseline controls adversary, LEGO controls good
    """

    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay
        self.cross_valid = args.cross_valid

        self.obs_space = obs_space
        self.cent_obs_space = cent_obs_space
        self.act_space = act_space

        self.num_good = args.num_good
        self.num_adversaries = args.num_adversaries
        self.n_agent = self.num_good + self.num_adversaries

        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.cross_valid == "forward":
            # LEGO for adversary, baseline for good
            self.adversary_type = 'lego'
            self.good_type = 'baseline'
            self.actor_adversary = LEGO_Actor(args, obs_space, act_space, 'adversary', device)
            self.critic_adversary = LEGO_Critic(args, obs_space, 'adversary', device)
            self.actor_good = Baseline_Actor(args, obs_space, act_space, 'good', device)
            self.critic_good = Baseline_Critic(args, cent_obs_space, 'good', device)
        elif self.cross_valid == "backward":
            # baseline for adversary, LEGO for good
            self.adversary_type = 'baseline'
            self.good_type = 'lego'
            self.actor_adversary = Baseline_Actor(args, obs_space, act_space, 'adversary', device)
            self.critic_adversary = Baseline_Critic(args, cent_obs_space, 'adversary', device)
            self.actor_good = LEGO_Actor(args, obs_space, act_space, 'good', device)
            self.critic_good = LEGO_Critic(args, obs_space, 'good', device)
        else:
            raise ValueError(f"Unknown cross_valid mode: {self.cross_valid}. Use 'forward' or 'backward'.")

        # Optimizers
        self.actor_optimizer_adversary = torch.optim.Adam(
            self.actor_adversary.parameters(), lr=self.lr, eps=self.opti_eps, weight_decay=self.weight_decay)
        self.actor_optimizer_good = torch.optim.Adam(
            self.actor_good.parameters(), lr=self.lr, eps=self.opti_eps, weight_decay=self.weight_decay)
        self.critic_optimizer_adversary = torch.optim.Adam(
            self.critic_adversary.parameters(), lr=self.critic_lr, eps=self.opti_eps, weight_decay=self.weight_decay)
        self.critic_optimizer_good = torch.optim.Adam(
            self.critic_good.parameters(), lr=self.critic_lr, eps=self.opti_eps, weight_decay=self.weight_decay)

    def _obs_to_graph(self, obs_flat):
        """Convert flat obs tensor (batch, obs_dim) to graph format (batch, obs_dim//2, 2) for LEGO."""
        return obs_flat.view(*obs_flat.shape[:-1], obs_flat.shape[-1] // 2, 2)

    def lr_decay(self, episode, episodes):
        """Decay the actor and critic learning rates."""
        update_linear_schedule(self.actor_optimizer_adversary, episode, episodes, self.lr)
        update_linear_schedule(self.actor_optimizer_good, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer_adversary, episode, episodes, self.critic_lr)
        update_linear_schedule(self.critic_optimizer_good, episode, episodes, self.critic_lr)

    def _call_actor(self, actor, obs, algo_type, role, masks, available_actions=None, deterministic=False):
        """Call the appropriate actor with correctly formatted obs."""
        if algo_type == 'lego':
            obs_input = self._obs_to_graph(obs)
            return actor(obs_input, masks, available_actions, deterministic)
        else:  # baseline
            if role == 'good':
                obs_input = obs[:, :-2]  # baseline trims last 2 features for good agents
            else:
                obs_input = obs
            return actor(obs_input, masks, available_actions, deterministic)

    def _call_critic(self, critic, obs, algo_type, role, masks, num_rollout=None):
        """Call the appropriate critic with correctly formatted obs."""
        if algo_type == 'lego':
            obs_input = self._obs_to_graph(obs)
            return critic(obs_input, masks)
        else:  # baseline
            # baseline critic expects (n_rollout, n_agents_team, obs_dim) centralized obs
            if role == 'adversary':
                n_team = self.num_adversaries
                obs_cent = obs.view(num_rollout, n_team, -1)
            else:
                n_team = self.num_good
                obs_cent = obs.view(num_rollout, n_team, -1)
                obs_cent = obs_cent[..., :-2]  # baseline trims for good critic too
            return critic(obs_cent, masks)

    def get_actions(self, cent_obs, obs, masks, available_actions=None, deterministic=False):
        """
        Compute actions and value function predictions for all agents.
        
        :param cent_obs: (np.ndarray) centralized observation, shape (n_rollout, n_agents, obs_dim).
        :param obs: (np.ndarray) concatenated obs, shape (n_rollout*n_agents, obs_dim).
        :param masks: (np.ndarray) masks, shape (n_rollout*n_agents, 1).
        """
        obs_t = check(obs).to(**self.tpdv)
        num_rollout = obs_t.size(0) // self.n_agent
        obs_t = obs_t.view(num_rollout, self.n_agent, -1)

        obs_adversary = obs_t[:, :self.num_adversaries, :].reshape(-1, obs_t.shape[-1])
        obs_good = obs_t[:, self.num_adversaries:, :].reshape(-1, obs_t.shape[-1])

        # --- Actor ---
        action_adv, log_prob_adv = self._call_actor(
            self.actor_adversary, obs_adversary, self.adversary_type, 'adversary',
            masks, available_actions, deterministic)
        action_good, log_prob_good = self._call_actor(
            self.actor_good, obs_good, self.good_type, 'good',
            masks, available_actions, deterministic)

        # Reshape and combine
        action_adv = action_adv.view(num_rollout, self.num_adversaries, -1)
        action_good = action_good.view(num_rollout, self.num_good, -1)
        log_prob_adv = log_prob_adv.view(num_rollout, self.num_adversaries, -1)
        log_prob_good = log_prob_good.view(num_rollout, self.num_good, -1)

        actions = torch.cat([action_adv, action_good], dim=1).reshape(-1, action_good.size(-1))
        action_log_probs = torch.cat([log_prob_adv, log_prob_good], dim=1).reshape(-1, log_prob_good.size(-1))

        # --- Critic ---
        value_adv = self._call_critic(
            self.critic_adversary, obs_adversary, self.adversary_type, 'adversary', masks, num_rollout)
        value_good = self._call_critic(
            self.critic_good, obs_good, self.good_type, 'good', masks, num_rollout)

        value_adv = value_adv.view(num_rollout, self.num_adversaries, -1)
        value_good = value_good.view(num_rollout, self.num_good, -1)
        values = torch.cat([value_adv, value_good], dim=1).reshape(-1, value_good.size(-1))

        return values, actions, action_log_probs

    def get_values(self, cent_obs, obs, masks):
        """
        Get value function predictions.
        :param cent_obs: (np.ndarray) centralized obs, shape (n_rollout, n_agents, obs_dim).
        :param obs: (np.ndarray) obs, shape (n_rollout*n_agents, obs_dim).
        :param masks: (np.ndarray) masks.
        """
        # Use the per-agent flattened `obs` (same handling as in get_actions)
        cent_obs_t = check(cent_obs).to(**self.tpdv)
        obs_t = check(obs).to(**self.tpdv)
        # obs: (n_rollout*n_agents, obs_dim)
        num_rollout = obs_t.size(0) // self.n_agent
        obs_t = obs_t.view(num_rollout, self.n_agent, -1)

        obs_adversary = obs_t[:, :self.num_adversaries, :].reshape(-1, obs_t.shape[-1])
        obs_good = obs_t[:, self.num_adversaries:, :].reshape(-1, obs_t.shape[-1])

        # Debug shapes (keep concise)

        value_adv = self._call_critic(
            self.critic_adversary, obs_adversary, self.adversary_type, 'adversary', masks, num_rollout)
        value_good = self._call_critic(
            self.critic_good, obs_good, self.good_type, 'good', masks, num_rollout)

        values_adv = value_adv.view(num_rollout, self.num_adversaries, -1)
        values_good = value_good.view(num_rollout, self.num_good, -1)
        values = torch.cat([values_adv, values_good], dim=1)
        return values

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, action, masks,
                         available_actions=None, active_masks=None):
        """
        Get action logprobs / entropy and value function predictions for actor update.
        """
        obs_t = check(obs).to(**self.tpdv)
        num_rollout = obs_t.size(0) // self.n_agent
        obs_t = obs_t.view(num_rollout, self.n_agent, -1)
        action = action.reshape(num_rollout, self.n_agent, -1)

        obs_adversary = obs_t[:, :self.num_adversaries, :].reshape(-1, obs_t.shape[-1])
        obs_good = obs_t[:, self.num_adversaries:, :].reshape(-1, obs_t.shape[-1])

        action_adversary = action[:, :self.num_adversaries, :].reshape(-1, action.shape[-1])
        action_good = action[:, self.num_adversaries:, :].reshape(-1, action.shape[-1])

        active_masks_t = active_masks.view(num_rollout, self.n_agent, -1)
        active_masks_adversary = active_masks_t[:, :self.num_adversaries, :].reshape(-1, *active_masks_t.shape[2:])
        active_masks_good = active_masks_t[:, self.num_adversaries:, :].reshape(-1, *active_masks_t.shape[2:])

        # --- Actor evaluate ---
        if self.adversary_type == 'lego':
            obs_adv_input = self._obs_to_graph(obs_adversary)
            log_prob_adv, entropy_adv = self.actor_adversary.evaluate_actions(
                obs_adv_input, action_adversary, masks, available_actions, active_masks_adversary)
        else:
            log_prob_adv, entropy_adv = self.actor_adversary.evaluate_actions(
                obs_adversary, action_adversary, masks, available_actions, active_masks_adversary)

        if self.good_type == 'lego':
            obs_good_input = self._obs_to_graph(obs_good)
            log_prob_good, entropy_good = self.actor_good.evaluate_actions(
                obs_good_input, action_good, masks, available_actions, active_masks_good)
        else:
            log_prob_good, entropy_good = self.actor_good.evaluate_actions(
                obs_good[:, :-2], action_good, masks, available_actions, active_masks_good)

        # --- Critic evaluate ---
        value_adv = self._call_critic(
            self.critic_adversary, obs_adversary, self.adversary_type, 'adversary', masks, num_rollout)
        value_good = self._call_critic(
            self.critic_good, obs_good, self.good_type, 'good', masks, num_rollout)

        return value_good, value_adv, log_prob_good, log_prob_adv, entropy_good, entropy_adv

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False):
        """Compute actions for evaluation."""
        obs_t = check(obs).to(**self.tpdv)
        num_rollout = obs_t.size(0) // self.n_agent
        obs_t = obs_t.view(num_rollout, self.n_agent, -1)

        obs_adversary = obs_t[:, :self.num_adversaries, :].reshape(-1, obs_t.shape[-1])
        obs_good = obs_t[:, self.num_adversaries:, :].reshape(-1, obs_t.shape[-1])

        action_adv, _ = self._call_actor(
            self.actor_adversary, obs_adversary, self.adversary_type, 'adversary',
            masks, available_actions, deterministic)
        action_good, _ = self._call_actor(
            self.actor_good, obs_good, self.good_type, 'good',
            masks, available_actions, deterministic)

        action_adv = action_adv.view(num_rollout, self.num_adversaries, -1)
        action_good = action_good.view(num_rollout, self.num_good, -1)
        actions = torch.cat([action_adv, action_good], dim=1).reshape(-1, action_good.size(-1))
        return actions
