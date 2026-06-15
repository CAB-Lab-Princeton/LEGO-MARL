"""Implements graph layers."""

import torch
import torch.nn as nn
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from .util import init
import torch.nn.functional as F

def make_group_adjacency(
    agent_groups, *, 
    self_loops: bool = False, 
    normalize: str | None = None, 
):
    """
    Build a block-diagonal adjacency where each group is fully connected internally
    and there are no inter-group edges.

    Args:
        agent_groups: list of ints, sizes per group, e.g. [2,3,4]
        self_loops: include self-loops inside each group
        normalize: None (raw), "row" (D^{-1}A), or "sym" (D^{-1/2} A D^{-1/2})
        device, dtype: optional torch device/dtype

    Returns:
        A: [N, N] dense adjacency (float)
        batch: [N] LongTensor mapping node -> group_id (like PyG)
        ptr: [num_groups+1] LongTensor, cumulative sizes (like PyG)
    """
    blocks = []
    batch = []
    for g_id, size in enumerate(agent_groups):
        eye = torch.eye(size)
        A = torch.ones(size, size,) - eye  # fully connected, no self
        if self_loops:
            A = A + eye
        blocks.append(A)
        batch.append(torch.full((size,), g_id))

    A = torch.block_diag(*blocks) if len(blocks) > 1 else blocks[0]
    batch = torch.cat(batch, dim=0)
    ptr = torch.tensor([0] + list(torch.cumsum(torch.tensor(agent_groups), dim=0).tolist()))

    if normalize is not None:
        # add tiny epsilon to avoid divide-by-zero for safety (though degrees won't be zero here)
        eps = 1e-12
        deg = A.sum(dim=1).clamp(min=eps)
        if normalize == "row":
            A = A / deg[:, None]
        elif normalize == "sym":
            inv_sqrt = deg.pow(-0.5)
            A = inv_sqrt[:, None] * A * inv_sqrt[None, :]
        else:
            raise ValueError("normalize must be None, 'row', or 'sym'")

    return A


class GraphConvLayer(Module):
    """Implements a GCN layer."""

    def __init__(self, input_dim: int, output_dim: int, use_ReLU: int, use_orthogonal: int):
        super(GraphConvLayer, self).__init__()
        
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        self.active_func = [nn.LeakyReLU(), nn.ReLU()][use_ReLU]
        
        gain_ = nn.init.calculate_gain(['leaky_relu','relu'][use_ReLU])
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain_)

        # input layer
        self.fc = init_(nn.Linear(input_dim, output_dim))
        self.norm = nn.LayerNorm(output_dim)
        
        self.input_dim = input_dim
        self.hidden_dim = output_dim

    def forward(self, input_feature, input_adj):
        feat = self.fc(input_feature)
        feat = torch.matmul(input_adj, feat)
        feat = self.active_func(feat)
        feat = self.norm(feat) #  use the normalization to slightly reduce the oversmoothing.
        return feat

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.input_dim) + ' -> ' \
               + str(self.hidden_dim) + ')'

class GraphomerLayer(Module):
    """Implements a Graphomer layer.
    Based on Paper: https://arxiv.org/abs/2501.01136
    Temporally, not support for the multi-head attention.
    """
    
    def __init__(self, input_dim: int, output_dim: int, use_ReLU: int, use_orthogonal: int):
        super(GraphomerLayer, self).__init__()
        
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        self.active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        
        gain_ = nn.init.calculate_gain(['tanh','relu'][use_ReLU])
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain_)

        # input layer
        
        self.V = init_(nn.Linear(input_dim, output_dim))
        self.K = init_(nn.Linear(input_dim, output_dim))
        self.Q = init_(nn.Linear(input_dim, output_dim))
        
        self.fc = init_(nn.Linear(output_dim, output_dim))
        
        self.norm = nn.LayerNorm(output_dim)
        
        self.input_dim = input_dim
        self.hidden_dim = output_dim

    def forward(self, input_feature, input_adj):
        '''
        input_featrue : (B,N,d_in)
        '''
        # we assume the fully-connected graph in each group.
        B, N, _ = input_feature.shape
        
        qx = self.Q(input_feature) # (B,N,d_out)
        kx = self.K(input_feature) # (B,N,d_out)
        vx = self.V(input_feature) # (B,N,d_out)
    
        logits = torch.matmul(qx, kx.transpose(-1, -2))
        # TODO: mask out the score given the graph connectivity
        
        adj = torch.ones(B, N, N, dtype=logits.dtype, device=logits.device)
        eye = torch.eye(N, device=logits.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj * (1.0 - eye)   # it makes the ego-agent feature updated as the nn.Linear.
        
        if N == 1 :
            attn = torch.ones(B, 1, 1, device=logits.device, dtype=logits.dtype)
        else:
            mask_val = torch.finfo(logits.dtype).min
            masked_logits = logits.masked_fill(adj == 0, mask_val)
            # TODO: add d_k to scale the logits
            attn = F.softmax(masked_logits, dim=-1) 
            
        agg = torch.matmul(attn, vx)
        
        feat = input_feature + agg
        feat = self.fc(feat)
        feat = self.active_func(feat)
        feat = self.norm(feat)  
        return feat

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.input_dim) + ' -> ' \
               + str(self.hidden_dim) + ')'
               
               
               
class MLPLayer(nn.Module):
    def __init__(self, input_dim, hidden_size, layer_N, use_orthogonal, use_ReLU):
        super(MLPLayer, self).__init__()
        self._layer_N = layer_N

        active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(['tanh', 'relu'][use_ReLU])

        def init_(m):
            return init(m , init_method, lambda x: nn.init.constant_(x, 0), gain=gain)

        self.fc1 = nn.Sequential(
            init_(nn.Linear(input_dim, hidden_size)), active_func, nn.LayerNorm(hidden_size))
        # self.fc_h = nn.Sequential(init_(
        #     nn.Linear(hidden_size, hidden_size)), active_func, nn.LayerNorm(hidden_size))
        # self.fc2 = get_clones(self.fc_h, self._layer_N)
        self.fc2 = nn.ModuleList([nn.Sequential(init_(
            nn.Linear(hidden_size, hidden_size)), active_func, nn.LayerNorm(hidden_size)) for i in range(self._layer_N)])

    def forward(self, x):
        x = self.fc1(x)
        for i in range(self._layer_N):
            x = self.fc2[i](x)
        return x

class MessageFunc(Module):
    """Implements a Message function"""

    def __init__(self, input_dim, hidden_size):
        super(MessageFunc, self).__init__()
        self.fe = nn.Linear(input_dim, hidden_size)
        self.input_dim = input_dim
        self.hidden_size = hidden_size

    def forward(self, input_feature):
        """
        :param x: [batch_size, n_agent, self.sa_dim] tensor
        :return msg: [batch_size, n_agent * n_agent, output_dim] tensor
        """
        n_agent = input_feature.size()[1]
        bz = input_feature.size()[0]
        x1 = input_feature.unsqueeze(2).repeat(1, 1, n_agent, 1)
        x1 = x1.view(bz, n_agent * n_agent, -1)
        x2 = input_feature.repeat(1, n_agent, 1)
        x = torch.cat((x1, x2), dim=2)
        msg = self.fe(x)
        return msg

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.input_dim) + ' -> ' \
               + str(self.hidden_size) + ')'

# TODO
class UpdateFunc(Module):
    """Implements a Message function"""

    def __init__(self, sa_dim, n_agents, hidden_size):
        super(UpdateFunc, self).__init__()
        self.fv = nn.Linear(hidden_size + sa_dim, hidden_size)
        self.input_dim = hidden_size + sa_dim
        self.output_dim = hidden_size
        self.n_agents = n_agents

    def forward(self, input_feature, x, extended_adj):
        """
          :param input_feature: [batch_size, n_agent ** 2, self.sa_dim] tensor
          :param x: [batch_size, n_agent, self.sa_dim] tensor
          :param extended_adj: [n_agent, n_agent ** 2] tensor
          :return v: [batch_size, n_agent, hidden_size] tensor
        """

        agg = torch.matmul(extended_adj, input_feature)
        x = torch.cat((agg, x), dim=2)
        v = self.fv(x)
        return v

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.input_dim) + ' -> ' \
               + str(self.output_dim) + ')'


#TODO
class Attention(Module):
    """
    Implementaion for getting the adjacency matrix based on the attention-mechanism.
    Args:
        Module (_type_): _description_
    """