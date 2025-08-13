import numpy as np
import math
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.utils import erdos_renyi_graph, add_self_loops
from torch_geometric.data import HeteroData

class GraphEncoder_spread:
    def __init__(self, args, device='cpu'):
        ''' Initialize a graph. '''
        self.args = args
        self.device = device
        self.n_agents = args.num_agents
    
        self.self_loop = args.self_loop

        # total feature dim per node: [vel_norm(1) + 2*n_agents + 2*n_agents]
        self.node_dim = 1 + 4 * self.n_agents

        # build a single edge_index for a fully‐connected undirected graph
        edge_index = erdos_renyi_graph(
            num_nodes=self.n_agents*2,
            edge_prob=1.0,    # sample all possible off‐diagonals
            directed=False,
        )
        
        # TODO: add the star edge_index
        
        if self.self_loop:
            edge_index, _ = add_self_loops(
                edge_index,
                num_nodes=self.n_agents * 2, # n_agent + n_landmark
                fill_value=1.0
            )
        self.edge_index = edge_index.long().to(self.device)

        # # set the teamid
        # self.teamid = torch.zeros(self.n_agents*2,1)
        # self.teamid[:self.n_agents,:] = 1.
        
    def encode(self, obs_batch: torch.Tensor):
        """
        obs_batch: Tensor of shape (num_rollout*num_agent, obs_dim)
        returns: [graph_0, graph_1, …, graph_{N-1}]
                 each graph_i is a torch_geometric.data
        """
        data_list = []
        # for each “ego” agent i
        for obs in obs_batch:
            # collect one Data per rollout
            x = obs.view(self.n_agents*2, -1)  # (num_agents+num_landmark, 2 or 3)
            # x = torch.cat([x, self.teamid], dim=1)
            data_list.append(Data(x=x, edge_index=self.edge_index))
        return data_list
    
# TODO: def edge_index_generator():

# graph_encoder_spread.py

class GraphEncoder_spread_v2:
    def __init__(self, args, device='cpu'):
        '''Initialize the graph encoder once.'''
        self.args      = args
        self.device    = device
        self.n_agents  = args.num_agents
        self.n_nodes   = self.n_agents 
        self.self_loop = args.self_loop

        # build a fixed edge_index for a fully‐connected undirected graph
        # edge_index = erdos_renyi_graph(
        #     num_nodes=self.n_nodes,
        #     edge_prob=1.0,
        #     directed=False,
        # )
        center = 0
        outer_nodes = torch.arange(1,  2*self.n_agents)

        # Create bidirectional edges between center and outer nodes
        edge_index = torch.stack([outer_nodes,                        # source nodes
                                  torch.full_like(outer_nodes, center)  # target node (center)
                                  ], dim=0)

        if self.self_loop:
            edge_index, _ = add_self_loops(
                edge_index,
                num_nodes=self.n_nodes,
                fill_value=1.0,
            )
        self.edge_index = edge_index.long().to(self.device)

    def encode(self, obs: torch.Tensor):
        """
        Encode one flattened obs vector into a PyG Data graph.

        Parameters
        ----------
        obs : torch.Tensor, shape (obs_dim,)
            A single agent’s _get_obs_ output: a flat vector of length obs_dim.

        Returns
        -------
        Data
            A torch_geometric Data object with:
              - x: node features, shape (n_nodes, feat_dim)
              - edge_index: pre‐computed
        """
        # reshape to (n_nodes, feat_dim)
        x = obs.reshape(self.n_nodes*2, -1)
        return Data(x=x, edge_index=self.edge_index)

    def batch_encode(self, obs_batch):
        """
        Encode a batch of obs vectors.

        Parameters
        ----------
        obs_batch : torch.Tensor, shape (B, obs_dim)

        Returns
        -------
        List[Data] of length B
        """
        return [ self.encode(obs_batch[i]) for i in range(obs_batch.shape[0]) ]


class GraphEncoder_spread_v3:
    # this is the heterogenous GNN version.
    def __init__(self, args, device='cpu'):
        '''Initialize the graph encoder once.'''
        self.args      = args
        self.device    = device
        self.n_agents  = args.num_agents
        self.n_nodes   = self.n_agents 
        self.self_loop = args.self_loop

        # build a fixed edge_index for a fully‐connected undirected graph
        # edge_index = erdos_renyi_graph(
        #     num_nodes=self.n_nodes,
        #     edge_prob=1.0,
        #     directed=False,
        # )]
        
        ######### undirect star graph ##########
        
        center = 0
        outer_nodes = torch.arange(1,  2*self.n_agents)

        # Create bidirectional edges between center and outer nodes
        edge_index = torch.stack([outer_nodes,                        # source nodes
                                  torch.full_like(outer_nodes, center)  # target node (center)
                                  ], dim=0)

        ######### direct star graph ##########
        landmark_nodes    = torch.arange(1, self.n_agents + 1)
        # other agents are indexed N+1 … 2N−1
        other_agent_nodes = torch.arange(self.n_agents + 1, 2 * self.n_agents)

        # edges from landmarks → self_agent
        self.edge_index_l2sa = torch.stack([
            landmark_nodes,                    # source: each landmark
            torch.full_like(landmark_nodes, center)  #  target: the center node (self_agent)
        ], dim=0)

        # edges from other_agents → self_agent
        self.edge_index_oa2sa = torch.stack([
            other_agent_nodes,                 
            torch.full_like(other_agent_nodes, center)
        ], dim=0)
        if self.self_loop:
            edge_index, _ = add_self_loops(
                edge_index,
                num_nodes=self.n_nodes,
                fill_value=1.0,
            )

        self.edge_index = edge_index.long().to(self.device)

    def encode(self, obs: torch.Tensor):
        """
        Encode one flattened obs vector into a PyG Data graph.

        Parameters
        ----------
        obs : torch.Tensor, shape (obs_dim,)
            A single agent’s _get_obs_ output: a flat vector of length obs_dim.

        Returns
        -------
        Data
            A torch_geometric Data object with:
              - x: node features, shape (n_nodes, feat_dim)
              - edge_index: pre‐computed
        """
        # reshape to (n_nodes, feat_dim)
        
        data = HeteroData()
        x = obs.reshape(self.n_nodes*2, -1)
        data['self_agent'].x    = x[:1,:]
        data['other_agent'].x   = x[-self.n_agents+1:,:]
        data['landmark'].x      = x[1:self.n_agents+1,:]
        
        data['other_agent','to','self_agent'].edge_index = self.edge_index_oa2sa
        data['landmark','to','self_agent'].edge_index    = self.edge_index_l2sa
        return data

    def batch_encode(self, obs_batch):
        """
        Encode a batch of obs vectors.

        Parameters
        ----------
        obs_batch : torch.Tensor, shape (B, obs_dim)

        Returns
        -------
        List[Data] of length B
        """
        return [ self.encode(obs_batch[i]) for i in range(obs_batch.shape[0]) ]

