import numpy as np
import math
import torch
from torch_geometric.data import Data, Batch
from torch_geometric.utils import erdos_renyi_graph, add_self_loops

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
        if self.self_loop:
            edge_index, _ = add_self_loops(
                edge_index,
                num_nodes=self.n_agents * 2, # n_agent + n_landmark
                fill_value=1.0
            )
        self.edge_index = edge_index.to(self.device)

    def encode(self, obs_batch):
        """
        obs_batch: Tensor of shape (B, N, obs_dim)
        returns: [batch_0, batch_1, …, batch_{N-1}]
                 each batch_i is a torch_geometric.data.Batch
        """
        # to tensor & device
        if not torch.is_tensor(obs_batch):
            obs_batch = torch.from_numpy(obs_batch).float()
        obs_batch = obs_batch.to(self.device)

        B, N, D = obs_batch.shape
        assert N == self.n_agents

        agent_graph_batches = []
        # for each “ego” agent i
        for i in range(N):
            # collect one Data per rollout
            data_list = []
            for b in range(B):
                obs = obs_batch[b]         # (N, obs_dim)
                ego   = obs[i]             # (obs_dim,)

                # 1) ego’s velocity → local‐frame orientation
                vel      = ego[0:2]        # (2,)
                vel_norm = vel.norm(p=2).clamp(min=1e-8)  # scalar

                # 2) landmarks and other‐agents are already given
                #    as relative positions in the MPE obs:
                lm_flat = ego[4 : 4 + 2*N]            # (2*N,)
                ag_flat = ego[4 + 2*N : -4]             # (2*(N-1),)

                lm_rel = lm_flat .view(N,     2)      # (N, 2)
                ag_rel = ag_flat.view(N - 1, 2)       # (N-1, 2)

                # 3) project everything into ego’s local frame
                
                lm_loc = self.project_to_local(vel, vel_norm, lm_rel)  # (N,2)
                ag_loc = self.project_to_local(vel, vel_norm, ag_rel)  # (N-1,2)
                
                # 4) self at origin + all neighbors
                self_feat = torch.zeros(1, 2, device=self.device)      # (1,2)
                x = torch.cat([self_feat, lm_loc, ag_loc], dim=0)      # (2*N,2)
                data_list.append(Data(x=x, edge_index=self.edge_index))

            # batch these B graphs for agent i
            agent_graph_batches.append(Batch.from_data_list(data_list))

        return agent_graph_batches
        
        # TODO: when the agents are too far to each other, we have to update the edge_index.
    
def project_to_local(vel, vel_norm, rel_pos, eps=1e-8):
    """
    rel_pos: (n_neighbors, 2)
    vel:     (2,)
    vel_norm:(1,)
    returns: (n_neighbors, 2)
    """
    # TODO: now we only use the right-handed frame, which is not support the reflection. 
    # TODO: check the case where v = [0,0]
    
    # proj onto x‐axis
    x = (rel_pos * vel).sum(dim=-1, keepdim=True) / vel_norm.clamp(min=eps)
    # proj onto y‐axis via perp‐dot: [-b_x v_y + b_y v_x] / ||v||
    y = (
        -rel_pos[:,0:1] * vel[1:2]
        + rel_pos[:,1:2] * vel[0:1]
    ) / vel_norm.clamp(min=eps)
    
    return torch.cat([x, y], dim=-1)
    