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
    
