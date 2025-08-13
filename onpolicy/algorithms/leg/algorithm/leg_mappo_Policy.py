import torch
from onpolicy.algorithms.leg.algorithm.leg_actor_critic import Actor, Critic
from onpolicy.utils.util import update_linear_schedule
from torch_geometric.data import Batch
from onpolicy.algorithms.utils.util import check

class LEG_MAPPOPolicy:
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

        self.obs_space = obs_space
        self.share_obs_space = cent_obs_space
        self.act_space = act_space

        self.actor = Actor(args, self.obs_space, self.act_space, self.device)
        self.critic = Critic(args, self.share_obs_space, self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=self.lr, eps=self.opti_eps,
                                                weight_decay=self.weight_decay)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=self.critic_lr,
                                                 eps=self.opti_eps,
                                                 weight_decay=self.weight_decay)
        
        self.tpdv = dict(dtype=torch.float32, device=device)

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
        graphs = graph_encoder.encode(obs) # tansfer the obs to graph, outputs a list: [graph_0, graph_1, ...., graph_{N-1}]
        batch = Batch.from_data_list(graphs)
        actions, action_log_probs = self.actor(batch,
                                               masks,
                                               available_actions,
                                               deterministic)

        values = self.critic(batch, masks)
    
        return values, actions, action_log_probs

    def get_values(self, obs, graph_encoder, masks):
        """
        Get value function predictions.
        :param obs (np.ndarray): input to the critic.
        :param rnn_states_critic: (np.ndarray) if critic is RNN, RNN states for critic.
        :param masks: (np.ndarray) denotes points at which RNN states should be reset.

        :return values: (torch.Tensor) value function predictions.
        """
        obs = check(obs).to(**self.tpdv)
        graphs = graph_encoder.encode(obs)
        batch = Batch.from_data_list(graphs)
        values = self.critic(batch, masks)
        return values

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
        graphs = graph_encoder.encode(obs)
        batch = Batch.from_data_list(graphs)
        action_log_probs, dist_entropy = self.actor.evaluate_actions(batch,
                                                                     rnn_states_actor,
                                                                     action,
                                                                     masks,
                                                                     available_actions,
                                                                     active_masks)

        values = self.critic(batch, masks)
        return values, action_log_probs, dist_entropy

    def act(self, obs, rnn_states_actor, masks, graph_encoder, available_actions=None, deterministic=False):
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
        graphs = graph_encoder.encode(obs)
        batch = Batch.from_data_list(graphs)
        actions, _ = self.actor(batch, masks, available_actions, deterministic)
        return actions
