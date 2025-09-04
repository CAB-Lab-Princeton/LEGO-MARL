import torch
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic_tag import R_Actor, R_Critic
from onpolicy.utils.util import update_linear_schedule


class R_MAPPOPolicy_tag:
    """
    MAPPO Policy  class. Wraps actor and critic networks to compute actions and value function predictions.

    :param args: (argparse.Namespace) arguments containing relevant model and policy information.
    :param obs_space: (gym.Space) observation space.
    :param cent_obs_space: (gym.Space) value function input space (centralized input for MAPPO, decentralized for IPPO).
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """

    def __init__(self, args, obs_space, cent_obs_space, act_space, device=torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay
        
        # kevin
        self._n_adversary = args.num_adversaries
        self._n_good = args.num_good

        self.obs_space_adversary = obs_space
        self.obs_space_good = obs_space
        
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        self.actor_adversary = R_Actor(args, self.obs_space_adversary, self.act_space, 'adversary', self.device)
        self.actor_good = R_Actor(args, self.obs_space_good, self.act_space, 'good', self.device)

        self.critic_adversary = R_Critic(args, self.share_obs_space, self.device)
        self.critic_good = R_Critic(args, self.share_obs_space, self.device)

        self.actor_optimizer_adversary = torch.optim.Adam(self.actor_adversary.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)

        self.actor_optimizer_good = torch.optim.Adam(self.actor_good.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)

        self.critic_optimizer_adversary = torch.optim.Adam(self.critic_adversary.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)

        self.critic_optimizer_good = torch.optim.Adam(self.critic_good.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)

        # kevin
        self.num_good = args.num_good
        self.num_adversaries = args.num_adversaries
        self.num_landmarks = args.num_obstacles
        self.n_agent = self.num_good + self.num_adversaries
        self._mask = torch.ones(self.critic_adversary.cent_obs_shape[0]+2*self.num_good, dtype=torch.bool)
        base = self.num_adversaries*self.actor_adversary.obs_shape[0]
        for i in range(self.num_good):
            self._mask[base + self.actor_adversary.obs_shape[0]-2:base + self.actor_adversary.obs_shape[0]] = False
            base += self.actor_adversary.obs_shape[0]

    def lr_decay(self, episode, episodes):
        """
        Decay the actor and critic learning rates.
        :param episode: (int) current training episode.
        :param episodes: (int) total number of training episodes.
        """
        update_linear_schedule(self.actor_adversary_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.actor_good_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks, available_actions=None,
                    deterministic=False):
        """
        Compute actions and value function predictions for the given inputs.
        :param cent_obs (np.ndarray): centralized input to the critic.
        :param obs (np.ndarray): local agent inputs to the actor.
        :param rnn_states_actor: (np.ndarray) if actor is RNN, RNN states for actor.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.
        :param available_actions: (np.ndarray) denotes which actions are available to agent
                                  (if None, all actions available)
        :param deterministic: (bool) whether the action should be mode of distribution or should be sampled.

        :return values: (torch.Tensor) value function predictions.
        :return actions: (torch.Tensor) actions to take.
        :return action_log_probs: (torch.Tensor) log probabilities of chosen actions.
        :return rnn_states_actor: (torch.Tensor) updated actor network RNN states.
        :return rnn_states_critic: (torch.Tensor) updated critic network RNN states.
        """
        num_rollout = obs.shape[0] // self.n_agent 
        obs = obs.reshape(num_rollout, self.n_agent, *obs.shape[1:])  # (12, 5, 9, 2)
        
        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])  # (24, 9, 2)
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])        # (24, 9, 2)

        action_good, action_log_probs_good, rnn_states_actor = self.actor_good(obs_good[:,:-2],
                                                            rnn_states_actor,
                                                            masks,
                                                            available_actions,
                                                            deterministic)

        action_adversary, action_log_probs_adversary, rnn_states_actor = self.actor_adversary(obs_adversary,
                                                                            rnn_states_actor,
                                                                            masks,
                                                                            available_actions,
                                                                            deterministic)
        
        action_good = action_good.view(num_rollout, self.num_good, -1)
        action_adversary = action_adversary.view(num_rollout, self.num_adversaries, -1)
        
        action_log_probs_good = action_log_probs_good.view(num_rollout, self.num_good, -1)
        action_log_probs_adversary = action_log_probs_adversary.view(num_rollout, self.num_adversaries, -1)
        
        action = torch.cat([action_adversary, action_good], dim=1).reshape(-1, action_good.size(-1))  # (60, action_dim)
        action_log_probs = torch.cat([action_log_probs_adversary, action_log_probs_good], dim=1).reshape(-1, action_log_probs_good.size(-1))
       
        cent_obs = cent_obs.reshape(num_rollout, self.n_agent, *cent_obs.shape[1:])  # (12, 5, 19, 2)
        cent_obs_adversary = cent_obs[:, :self.num_adversaries, ...].reshape(-1, *cent_obs.shape[2:])[:, self._mask]
        cent_obs_good = cent_obs[:, self.num_adversaries:, ...].reshape(-1, *cent_obs.shape[2:])[:, self._mask]
        
        value_adversary, rnn_states_critic = self.critic_adversary(cent_obs_adversary, rnn_states_critic, masks)
        value_good, rnn_states_critic = self.critic_good(cent_obs_good, rnn_states_critic, masks)        

        value_good = value_good.view(num_rollout, self.num_good, -1)
        value_adversary = value_adversary.view(num_rollout, self.num_adversaries, -1)
        value = torch.cat([value_adversary, value_good], dim=1).reshape(-1, value_good.size(-1))
        
        return value, action, action_log_probs, rnn_states_actor, rnn_states_critic

    def get_values(self, cent_obs, rnn_states_critic, masks):
        """
        Get value function predictions.
        :param cent_obs (np.ndarray): centralized input to the critic.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.

        :return values: (torch.Tensor) value function predictions.
        """
        num_rollout = cent_obs.shape[0] // self.n_agent 
        cent_obs = cent_obs.reshape(num_rollout, self.n_agent, *cent_obs.shape[1:])  # (12, 5, 19, 2)
        cent_obs_adversary = cent_obs[:, :self.num_adversaries, ...].reshape(-1, *cent_obs.shape[2:])[:, self._mask]
        cent_obs_good = cent_obs[:, self.num_adversaries:, ...].reshape(-1, *cent_obs.shape[2:])[:, self._mask]
        
        values_good, _ = self.critic_good(cent_obs_good, rnn_states_critic, masks)
        values_adversary, _ = self.critic_adversary(cent_obs_adversary, rnn_states_critic, masks)
        values_good = values_good.view(num_rollout, self.num_good, -1)
        values_adversary = values_adversary.view(num_rollout, self.num_adversaries, -1)
        values = torch.cat([values_adversary, values_good], dim=1).reshape(-1, values_good.size(-1))
        return values

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, action, masks,
                         available_actions=None, active_masks=None):
        """
        Get action logprobs / entropy and value function predictions for actor update.
        :param cent_obs (np.ndarray): centralized input to the critic.
        :param obs (np.ndarray): local agent inputs to the actor.
        :param rnn_states_actor: (np.ndarray) if actor is RNN, RNN states for actor.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param action: (np.ndarray) actions whose log probabilites and entropy to compute.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.
        :param available_actions: (np.ndarray) denotes which actions are available to agent
                                  (if None, all actions available)
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead.

        :return values: (torch.Tensor) value function predictions.
        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """
        num_rollout = obs.shape[0] // self.n_agent 
        obs = obs.reshape(num_rollout, self.n_agent, *obs.shape[1:])  # (12, 5, 9, 2)
        action = action.reshape(num_rollout, self.n_agent, -1)
        
        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])  # (24, 9, 2)
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])        # (24, 9, 2)
        
        action_adversary = action[:, :self.num_adversaries, ...].reshape(-1, action.shape[-1])      
        action_good = action[:, self.num_adversaries:, ...].reshape(-1, action.shape[-1])  
         
        active_masks = active_masks.view(num_rollout, self.n_agent, -1)
        active_masks_adversary = active_masks[:, :self.num_adversaries, ...].reshape(-1, *active_masks.size()[2:])
        active_masks_good = active_masks[:, self.num_adversaries:, ...].reshape(-1, *active_masks.size()[2:])

        action_log_probs_good, dist_entropy_good = self.actor_adversary.evaluate_actions(obs_good,
                                                                     rnn_states_actor,
                                                                     action_good,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks_good)

        action_log_probs_adversary, dist_entropy_adversary = self.actor_adversary.evaluate_actions(obs_adversary,
                                                                     rnn_states_actor,
                                                                     action_adversary,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks_adversary)

        cent_obs = cent_obs.reshape(num_rollout, self.n_agent, *cent_obs.shape[1:])  # (12, 5, 19, 2)
        cent_obs_adversary = cent_obs[:, :self.num_adversaries, ...].reshape(-1, *cent_obs.shape[2:])[:, self._mask]
        cent_obs_good = cent_obs[:, self.num_adversaries:, ...].reshape(-1, *cent_obs.shape[2:])[:, self._mask]
        
        value_adversary, _ = self.critic_adversary(cent_obs_adversary, rnn_states_critic, masks)
        value_good, _ = self.critic_good(cent_obs_good, rnn_states_critic, masks)
        
        return value_good, value_adversary, action_log_probs_good, action_log_probs_adversary, dist_entropy_good, dist_entropy_adversary

    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False):
        """
        Compute actions using the given inputs.
        :param obs (np.ndarray): local agent inputs to the actor.
        :param rnn_states_actor: (np.ndarray) if actor is RNN, RNN states for actor.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.
        :param available_actions: (np.ndarray) denotes which actions are available to agent
                                  (if None, all actions available)
        :param deterministic: (bool) whether the action should be mode of distribution or should be sampled.
        """
        num_rollout = obs.shape[0] // self.n_agent 
        obs = obs.reshape(num_rollout, self.n_agent, *obs.shape[1:])  # (12, 5, 9, 2)
        
        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])  # (24, 9, 2)
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])        # (24, 9, 2)
        
        
        action_good, _, rnn_states_actor = self.actor_good(obs_good[:,:-2],
                                                            rnn_states_actor,
                                                            masks,
                                                            available_actions,
                                                            deterministic)

        action_adversary, _, rnn_states_actor = self.actor_adversary(obs_adversary,
                                                                            rnn_states_actor,
                                                                            masks,
                                                                            available_actions,
                                                                            deterministic)
        action_good = action_good.view(num_rollout, self.num_good, -1)
        action_adversary = action_adversary.view(num_rollout, self.num_adversaries, -1)

        actions = torch.cat([action_adversary, action_good], dim=1).reshape(-1, action_good.size(-1))  # (60, action_dim)
        
        return actions, rnn_states_actor
