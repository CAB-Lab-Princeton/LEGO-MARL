import torch
import torch.nn as nn
from onpolicy.algorithms.utils.util import init, check
from onpolicy.algorithms.utils.gnn import GNNBase
from onpolicy.algorithms.utils.act import ACTLayer
from onpolicy.algorithms.utils.popart import PopArt
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from onpolicy.utils.util import get_shape_from_obs_space

class Actor(nn.Module):
    """
    Actor network class for LEGO. Outputs actions given observations (transfered).
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param obs_space: (gym.Space) observation space.
    :param action_space: (gym.Space) action space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, obs_space, action_space, role=None, device=torch.device("cpu")):
        super(Actor, self).__init__()
        self.hidden_size = args.hidden_size
        self.n_good = args.num_good
        self.n_adversary = args.num_adversaries
        self.num_agents = self.n_good + self.n_adversary

        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._use_policy_active_masks = args.use_policy_active_masks
        self.tpdv = dict(dtype=torch.float32, device=device)

        obs_shape = get_shape_from_obs_space(obs_space)
        self.base = GNNBase(args, obs_shape, role = role) # get the feature

        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain, args)

        # pooling
        if args.pooling == 'mean':
            self.pool = global_mean_pool
        elif args.pooling == 'max':
            self.pool = global_max_pool
        elif args.pooling == 'add':
            self.pool = global_add_pool
        else:
            raise ValueError(
                f"Unknown pooling type: {args.pooling!r}. "
                f"Valid options are: 'mean', 'max', 'add'."
            )
        
        self.to(device)
        self.algo = args.algorithm_name
        self.hetero = args.hetero
        
    def forward(self, batch_graph, masks, available_actions=None, deterministic=False):
        """
        Compute actions from the given inputs.
        :param obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (np.ndarray / torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param deterministic: (bool) whether to sample from action distribution or return the mode.

        :return actions: (torch.Tensor) actions to take.
        :return action_log_probs: (torch.Tensor) log probabilities of taken actions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        # choice 1: only take the ego agent feature
        if self.hetero:
            actor_features = self.base(batch_graph, batch_graph)  # in hetero, we don't use graph data structure
        else: 
            actor_features = self.base(batch_graph, batch_graph)
        # choice 2: take the global pooling
        # actor_features_agent = self.pool(self.base(batch_graph.x, batch_graph.edge_index, batch_graph.batch), batch_graph.batch)
        
        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)
        
        return actions, action_log_probs    

    def evaluate_actions(self, batch_graph, action, masks, available_actions=None, active_masks=None):
        """
        Compute log probability and entropy of given actions.
        :param obs: (torch.Tensor) observation inputs into network.
        :param action: (torch.Tensor) actions whose entropy and log probability to evaluate.
        :param rnn_states: (torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (torch.Tensor) mask tensor denoting if hidden states should be reinitialized to zeros.
        :param available_actions: (torch.Tensor) denotes which actions are available to agent
                                                              (if None, all actions available)
        :param active_masks: (torch.Tensor) denotes whether an agent is active or dead.

        :return action_log_probs: (torch.Tensor) log probabilities of the input actions.
        :return dist_entropy: (torch.Tensor) action distribution entropy for the given inputs.
        """
        # obs = check(obs).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)

        # choice 1: only take the ego agent feature
        if self.hetero:
            actor_features = self.base(batch_graph, batch_graph)  # in hetero, we don't use graph data structure
        else: 
            actor_features = self.base(batch_graph, batch_graph)
        # choice 2: take the global pooling
        # actor_features_agent = self.pool(self.base(batch_graph.x, batch_graph.edge_index), batch_graph.batch)

        # if self._use_naive_recurrent_policy or self._use_recurrent_policy:
        #     actor_features, rnn_states = self.rnn(actor_features, rnn_states, masks)
        action_log_probs, dist_entropy = self.act.evaluate_actions(actor_features,
                                                                   action, available_actions,
                                                                   active_masks=
                                                                   active_masks if self._use_policy_active_masks
                                                                   else None)

        return action_log_probs, dist_entropy
    
class Critic(nn.Module):
    """
    Critic network class for MAPPO. Outputs value function predictions given centralized input (MAPPO) or
                            local observations (IPPO).
    :param args: (argparse.Namespace) arguments containing relevant model information.
    :param cent_obs_space: (gym.Space) observation space.
    :param device: (torch.device) specifies the device to run on (cpu/gpu).
    """
    def __init__(self, args, obs_space, role=None, device=torch.device("cpu")):
        super(Critic, self).__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._use_popart = args.use_popart
        self._pooling = args.pooling
        self.num_good = args.num_good
        self.num_adversary = args.num_adversaries
        self.n_agent = self.num_good + self.num_adversary

        self.tpdv = dict(dtype=torch.float32, device=device)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]

        obs_shape = get_shape_from_obs_space(obs_space)
 
        self.base = GNNBase(args, obs_shape, role=role)
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))

        if self._use_popart:
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))
        
        self.to(device)
        self.hetero = args.hetero

    def forward(self, batch_graph, masks):
        """
        Compute actions from the given inputs.
        :param cent_obs: (np.ndarray / torch.Tensor) observation inputs into network.
        :param rnn_states: (np.ndarray / torch.Tensor) if RNN network, hidden states for RNN.
        :param masks: (np.ndarray / torch.Tensor) mask tensor denoting if RNN states should be reinitialized to zeros.

        :return values: (torch.Tensor) value function predictions.
        :return rnn_states: (torch.Tensor) updated RNN hidden states.
        """
        # cent_obs = check(cent_obs).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)   # TODO: now the mask doesn't used
        
        # choice 1: only take the ego agent feature
        if self.hetero:
            critic_features = self.base(batch_graph, batch_graph)  # in hetero, we don't use graph data structure
        else: 
            critic_features = self.base(batch_graph, batch_graph)
        # choice 2: take the global pooling
        # critic_features = self.pool(self.base(batch_graph.x, batch_graph.edge_index),  batch_graph.batch)

        # ###### pooling #####
        # critic_features = critic_features.view(-1, self.n_agent, self.base.hidden_size) 
        # if self._pooling == 'mean':
        #     critic_features = critic_features.mean(dim=1)
        # elif self._pooling == 'max':
        #     critic_features = critic_features.max(dim=1)
        # elif self._pooling == 'add':
        #     critic_features = critic_features.sum(dim=1)
        
        values = self.v_out(critic_features)  # it's not a probability model
        return values
