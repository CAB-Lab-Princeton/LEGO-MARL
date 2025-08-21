import torch
from onpolicy.algorithms.leg.algorithm.leg_actor_critic import Actor, Critic
from onpolicy.utils.util import update_linear_schedule
from torch_geometric.data import Batch
from onpolicy.algorithms.utils.util import check

class LEG_MAPPOPolicy_v3_comp:
    """
    MAPPO Policy  class. Wraps actor and critic networks to compute actions and value function predictions.

    :param args: (argparse.Namespace) arguments containing relevant model and policy information.
    :param obs_space: (gym.Space) observation space.
    :param cent_obs_space: (gym.Space) value function input space (centralized input for MAPPO, decentralized for IPPO).
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """

    def __init__(self, args, obs_space_good, obs_space_adversary, act_space, device=torch.device("cpu")):
        self.device = device
        self.lr = args.lr
        self.critic_lr = args.critic_lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay

        self.obs_space_good = obs_space_good
        self.obs_space_adversary = obs_space_adversary
        
        self.act_space = act_space

        self.actor_good = Actor(args, self.obs_space_good, self.act_space, 'good', self.device)
        self.actor_adversary = Actor(args, self.obs_space_adversary, self.act_space, 'adversary', self.device)

        self.critic_good = Critic(args, self.obs_space_good,'good', self.device)
        self.critic_adversary = Critic(args, self.obs_space_adversary,'adversary', self.device)

        self.actor_optimizer_good = torch.optim.Adam(self.actor_good.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)
        
        self.actor_optimizer_adversary = torch.optim.Adam(self.actor_adversary.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)
        
        self.critic_optimizer_good = torch.optim.Adam(self.critic_good.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)
        
        self.critic_optimizer_adversary = torch.optim.Adam(self.critic_adversary.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)
        
        self.tpdv = dict(dtype=torch.float32, device=device)
        
        self.num_good = args.num_good
        self.num_adversaries = args.num_adversaries
        self.n_agent = self.num_good + self.num_adversaries

    def lr_decay(self, episode, episodes):
        """
        Decay the actor and critic learning rates.
        :param episode: (int) current training episode.
        :param episodes: (int) total number of training episodes.
        """
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)

    def get_actions(self, cent_obs, obs, masks, graph_encoder, available_actions=None,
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
        # kevin: for the consistance, the obs and cent_obs here are the same, i.e., the input graph
        # assert isinstance(obs, Data), f"data must be a PyG Data object, not {type(obs)}"
        # assert isinstance(cent_obs, Data), f"data must be a PyG Data object, not {type(cent_obs)}"
        # assert obs == cent_obs, "The actor and critic should share the same input."
        
        # now we have to transfer the obs into the subgraphs
        obs = check(obs).to(**self.tpdv)
        num_rollout = obs.size(0) // self.n_agent 
        obs = obs.view(num_rollout, self.n_agent, *obs.shape[1:])  # (12, 5, 9, 2)
        
        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])        # (24, 9, 2)
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])   # (36, 9, 2)

        action_good, action_log_probs_good = self.actor_good(obs_good,
                                               masks,
                                               available_actions,
                                               deterministic)
        
        action_adversary, action_log_probs_adversary = self.actor_adversary(obs_adversary,
                                               masks,
                                               available_actions,
                                               deterministic)
        
        action_good = action_good.view(num_rollout, self.num_good, -1)
        action_adversary = action_adversary.view(num_rollout, self.num_adversaries, -1)
        
        
        action_log_probs_good = action_log_probs_good.view(num_rollout, self.num_good, -1)
        action_log_probs_adversary = action_log_probs_adversary.view(num_rollout, self.num_adversaries, -1)

        action = torch.cat([action_adversary, action_good], dim=1).reshape(-1, action_good.size(-1))  # (60, action_dim)
        action_log_probs = torch.cat([action_log_probs_adversary, action_log_probs_good], dim=1).reshape(-1, action_log_probs_good.size(-1))
       
        value_good = self.critic_good(obs_good, masks)
        value_adversary = self.critic_adversary(obs_adversary, masks)
        value_good = value_good.view(num_rollout, self.num_good, -1)
        value_adversary = value_adversary.view(num_rollout, self.num_adversaries, -1)
        value = torch.cat([value_adversary, value_good], dim=1).reshape(-1, value_good.size(-1))
        
        # return value_good, value_adversary, action_good, action_adversary, action_log_probs_good, action_log_probs_adversary
        return value, action, action_log_probs

    def get_values(self, obs, graph_encoder, masks):
        """
        Get value function predictions.
        :param obs (np.ndarray): input to the critic.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.

        :return values: (torch.Tensor) value function predictions.
        """
        obs = check(obs).to(**self.tpdv)
        num_rollout = obs.size(0) // self.n_agent 
        obs = obs.view(num_rollout, self.n_agent, *obs.shape[1:])  # (12, 5, 9, 2)
        
        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])        # (24, 9, 2)
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])   # (36, 9, 2)
        
        value_good = self.critic_good(obs_good, masks)
        value_adversary = self.critic_adversary(obs_adversary, masks)
        value_good = value_good.view(num_rollout, self.num_good, -1)
        value_adversary = value_adversary.view(num_rollout, self.num_adversaries, -1)
        value = torch.cat([value_adversary, value_good], dim=1).reshape(-1, value_good.size(-1))

        return value

    def evaluate_actions(self, cent_obs, obs, graph_encoder, rnn_states_actor, rnn_states_critic, action, masks,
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
        # now we have to transfer the obs into the subgraphs
        
        obs = check(obs).to(**self.tpdv)
        num_rollout = obs.size(0) // self.n_agent 
        obs = obs.view(num_rollout, self.n_agent, *obs.shape[1:]) 
        action = action.reshape(num_rollout, self.n_agent, -1)

        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])  
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])  
        
        action_adversary = action[:, :self.num_adversaries, ...].reshape(-1, action.shape[-1])      
        action_good = action[:, self.num_adversaries:, ...].reshape(-1, action.shape[-1])   

        active_masks = active_masks.view(num_rollout, self.n_agent, -1)
        active_masks_adversary = active_masks[:, :self.num_adversaries, ...].reshape(-1, *active_masks.size()[2:])
        active_masks_good = active_masks[:, self.num_adversaries:, ...].reshape(-1, *active_masks.size()[2:])

        action_log_probs_good, dist_entropy_good = self.actor_good.evaluate_actions(obs_good,
                                                                     action_good,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks_good)

        action_log_probs_adversary, dist_entropy_adversary = self.actor_adversary.evaluate_actions(obs_adversary,
                                                                     action_adversary,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks_adversary)

        value_good = self.critic_good(obs_good, masks)
        value_adversary = self.critic_adversary(obs_adversary, masks)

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
        
        obs = check(obs).to(**self.tpdv)
        num_rollout = obs.size(0) // self.n_agent 
        obs = obs.view(num_rollout, self.n_agent, *obs.shape[1:]) 
        obs_adversary = obs[:, :self.num_adversaries, ...].reshape(-1, *obs.shape[2:])
        obs_good = obs[:, self.num_adversaries:, ...].reshape(-1, *obs.shape[2:])
        masks = masks.reshape(num_rollout, self.n_agent, -1)
        masks_adversary = masks[:, :self.num_adversaries, ...].reshape(-1, *masks.shape[2:])
        masks_good = masks[:, self.num_adversaries:, ...].reshape(-1, *masks.shape[2:])
        
        actions_good, _ = self.actor_good(obs_good, masks_good, available_actions, deterministic)
        actions_adversary, _ = self.actor_adversary(obs_adversary, masks_adversary, available_actions, deterministic)

        actions = torch.cat([actions_adversary, actions_good], dim=0).reshape(-1, actions_good.size(-1))  # (60, action_dim)
        
        return actions
