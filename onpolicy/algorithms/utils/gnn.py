import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, HeteroConv
from .util import init
from .gnn_layer import GraphConvLayer, GraphomerLayer, MessageFunc, make_group_adjacency
from torch_geometric.nn.pool import global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import remove_self_loops
from .egnn import E2GN2Layer, EGNNLayer, make_fully_connected_edge_index

class GraphConvLayer(nn.Module):
    def __init__(self, args, obs_shape):
        super(GraphConvLayer, self).__init__()
        self._use_feature_normalization = args.use_feature_normalization
        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self._stacked_frames = args.stacked_frames
        self._layer_N = args.layer_N
        self.hidden_size = args.hidden_size
        self._num_agents = args.num_agents
        
        obs_dim = obs_shape[0]
        self.conv1 = GCNConv(obs_dim, self.hidden_size)
        self.conv2 = GCNConv(self.hidden_size, self.hidden_size)
        self.lin1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.lin2 = nn.Linear(self.hidden_size, self.hidden_size)
        
        self.use_ReLU = self._use_ReLU
        self.active_func = [nn.Tanh(), nn.ReLU()][self._use_ReLU]
        # Initialize weights
        if self._use_orthogonal:
            init(self.conv1.lin, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0))
            init(self.conv2.lin, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0))
            init(self.lin1, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0))
            init(self.lin2, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0))
            
        else:
            init(self.conv1.lin, nn.init.xavier_uniform_, lambda x: nn.init.constant_(x, 0))
            init(self.conv2.lin, nn.init.xavier_uniform_, lambda x: nn.init.constant_(x, 0))
            init(self.lin1, nn.init.xavier_uniform_, lambda x: nn.init.constant_(x, 0))
            init(self.lin2, nn.init.xavier_uniform_, lambda x: nn.init.constant_(x, 0))
        
        self.norm = nn.LayerNorm(self.hidden_size)
        
        self.register_buffer("base_edge_index", self._build_fully_connected_edge_index(self._num_agents))
        
    def _build_fully_connected_edge_index(self, n_nodes: int) -> torch.LongTensor:
        """Build edge_index for a fully connected graph with self-loops."""
        idx = torch.arange(n_nodes, dtype=torch.long)
        row = idx.repeat_interleave(n_nodes)
        col = idx.repeat(n_nodes)
        return torch.stack([row, col], dim=0)

    def _build_batched_edge_index(self, batch_size: int, device: torch.device) -> torch.LongTensor:
        """Repeat base edge_index with node offsets for a batch of graphs."""
        if batch_size == 1:
            return self.base_edge_index.to(device)

        num_nodes = self._num_agents
        base = self.base_edge_index.to(device)
        offsets = (torch.arange(batch_size, device=device) * num_nodes).view(-1, 1, 1)
        edge_index = base.view(1, 2, -1) + offsets
        return edge_index.reshape(2, -1)
        
    
    def forward(self, x):
        # x: [B, N, F]
        batch_size, num_nodes, feat_dim = x.shape
        # if num_nodes != self._num_agents:
            # raise ValueError(f"Expected num_nodes={self._num_agents}, got {num_nodes}.")

        edge_index = self._build_batched_edge_index(batch_size, x.device)
        batch = torch.arange(batch_size, device=x.device).repeat_interleave(num_nodes)

        x = x.reshape(batch_size * num_nodes, feat_dim)
        try:
            x = self.conv1(x, edge_index)
        except RuntimeError as e:
            # Log shapes for debugging
            try:
                weight_shape = tuple(self.conv1.lin.weight.shape)
            except Exception:
                weight_shape = None
            print("[DEBUG] GraphConvLayer.conv1 failed:")
            print("  input reshaped shape:", x.shape)
            print("  expected lin weight shape:", weight_shape)
            raise
        x = self.active_func(x)
        x = self.lin1(x)
        x = self.norm(x)
        x = self.conv2(x, edge_index)
        x = self.active_func(x)
        x = self.lin2(x)
        x = self.norm(x)
        x = global_max_pool(x, batch)
        x = x.unsqueeze(1).repeat(1, num_nodes, 1)  # [12, 3, 1]
        return x


# This is the PyG version, may not work for boosting the speed
class GNNLayer(nn.Module):
    def __init__(
        self,
        conv_type: str,
        input_dim: int,
        hidden_size: int,
        layer_N: int,
        n_agent: int,
        dropout: float,
        use_orthogonal: bool,
        use_ReLU: bool,
        readout: str):
        
        super(GNNLayer, self).__init__()
        self._layer_N = layer_N
        self._dropout = dropout
        self._conv_type = conv_type.upper()
        self._adj = None  # cache for adjacency matrix

        # Activation & init
        self.active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        self.read_out = readout
        self.agent_groups = [1, n_agent] # split the velocity and the position
        self.group_indices = []
        start = 0
        for size in self.agent_groups:
            indices = list(range(start, start + size))
            self.group_indices.append(indices)
            start += size
        
        # Build layers: all output hidden_size
        self.message_fn = nn.ModuleList()
        for _ in self.agent_groups:
            fn = nn.ModuleList([nn.Linear(input_dim, hidden_size)])
            for _ in range(layer_N):
                fn.append(GraphomerLayer(hidden_size, hidden_size, use_ReLU, use_orthogonal))
                # fn.append(GCNConv(hidden_size, hidden_size))
            self.message_fn.append(fn)
    
        self.register_buffer('adj', make_group_adjacency(self.agent_groups).to(torch.float32))
        
        dim = len(self.agent_groups) * hidden_size
        self.fn_read = nn.Sequential(nn.Linear(dim, hidden_size), self.active_func)
        
        if readout == 'avg':
            self.pool = lambda t, dim: torch.mean(t, dim=dim)
        elif readout == 'max':
            self.pool = lambda t, dim: torch.max(t, dim=dim).values
        else:
            raise NotImplementedError

    def get_adj(self, device):
        # Only regenerate if agent_groups changes or device changes
        if (self._adj is None or
            self._adj.shape[0] != sum(self.agent_groups) or
            self._adj.device != device):
            self._adj = make_group_adjacency(self.agent_groups).to(device).to(torch.float32)
        return self._adj
    
    def mlp_out(self, features:list):
        """
        param : [batch_size, n_agent, self.sa_dim] tensor
        features: list of tensors, each of shape [B, n_group_agents, hidden_size]
        """
        feat_all = []
        for feat in features:
            feat = self.pool(feat, dim=1)  # pool over agents within group -> [B, hidden]
            feat_all.append(feat)
        # concatnate the features
        feature = torch.cat(feat_all, dim=-1) # [B, G*hidden]
        return self.fn_read(feature)

    def forward(self, x:torch.Tensor, edge_index):
        # a) update the message among agent groups
        adj = self.get_adj(x.device)
        embedding = []
        for idx,fn in zip(self.group_indices, self.message_fn):
            idx_t = torch.tensor(idx, device=x.device, dtype=torch.long)
            x_g = x.index_select(dim=1, index=idx_t)    # [B, n_g, in_dim]
            adj_g = adj.index_select(0, idx_t).index_select(1, idx_t)  # [n_g, n_g]
            h = x_g
            for layer in fn:
                if  isinstance(layer,nn.Linear):
                    h = layer(h) 
                    h = self.active_func(h)    #nn.Linear is not followed with activate function
                else:
                    h = layer(h, adj_g)
            embedding.append(h)
        
        out = self.mlp_out(embedding)
        return out


class GNNLayer_Hetero(nn.Module):
    def __init__(self,
                 conv_type: str,
                 input_dim: int,
                 hidden_size: int,
                 layer_N: int,
                 heads: int,
                 dropout: float,
                 use_orthogonal: bool,
                 use_ReLU: bool,
                 use_attention: bool,
                 agent_groups: list,
                 read_out: str):
        """
        :param agent_groups: list, represents number of agents in each group, agents in the same
        group are homogeneous. Agents in different groups are heterogeneous
        ex. agent_groups = [4] --> Group one has has agent 0, agent 1, agent 2, agent 3
            agent_groups =[2, 3] --> Group one has agent 0, agent 1.
                                     Group two has agent 2, agent 3, agent 4
            agent_groups =[2,3,4] --> Group one has agent 0, agent 1.
                                      Group two has agent 2, agent 3, agent 4.
                                      Group three has has agent 5, agent 6, agent 7
        :param  conv_type: str, choose the message fucntion method
        choose from [GCN, GAT, MLP]. (GAT) not implemented yet
        :param read_out: str, choose the feature update metthod
        chose from [avg, max, mlp]
        :param use_attention: if we use attention mechanism to get the edge weights
        """
        super().__init__()
        self.agent_groups = agent_groups
        self._adj = None  # cache for adjacency matrix
        
        self.active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        
        self.group_indices = []
        start = 0
        for size in agent_groups:
            indices = list(range(start, start + size))
            self.group_indices.append(indices)
            start += size
        
        # 2) build the block for message passing
        self.message_fn = nn.ModuleList()
        if conv_type in ['GNN','GCN','GAT']:
            for _ in self.agent_groups:
                fn = nn.ModuleList([GraphConvLayer(input_dim, hidden_size, use_ReLU, use_orthogonal)])
                for _ in range(layer_N):
                    fn.append(GraphConvLayer(hidden_size, hidden_size, use_ReLU, use_orthogonal))
                self.message_fn.append(fn)
        elif conv_type in ['Graphomer']:
            for _ in self.agent_groups:
                fn = nn.ModuleList([nn.Linear(input_dim, hidden_size)])
                for _ in range(layer_N):
                    fn.append(GraphomerLayer(hidden_size, hidden_size, use_ReLU, use_orthogonal))
                self.message_fn.append(fn)
        elif conv_type in ['MLP']:
            # TODO 
            raise NotImplementedError
        else:
            raise NotImplementedError
        
        # 3) build the feature update function
        dim = len(self.agent_groups) * hidden_size
        self.fn_read = nn.Sequential(nn.Linear(dim, hidden_size), self.active_func)
        self.readout = self.mlp_out
            
        # 4) build the attention-block (if needed)
        # TODO
        if use_attention:  # ignore it, it has been built in the Graphomer.
            raise NotImplementedError
        else:
            self.register_buffer('adj',make_group_adjacency(agent_groups).to(torch.float32))  # stays on model's device
            # self.register_buffer('adj',make_group_adjacency([4,4]).to(torch.float32))

        if read_out == 'avg':
            self.pool = lambda t, dim: torch.mean(t, dim=dim)
        elif read_out == 'max':
            self.pool = lambda t, dim: torch.max(t, dim=dim).values
        else:
            raise NotImplementedError

    def get_adj(self, device):
        # Only regenerate if agent_groups changes or device changes
        if (self._adj is None or
            self._adj.shape[0] != sum(self.agent_groups) or
            self._adj.device != device):
            self._adj = make_group_adjacency(self.agent_groups).to(device).to(torch.float32)
        return self._adj
    
    def mlp_out(self, features:list):
        """
        param : [batch_size, n_agent, self.sa_dim] tensor
        features: list of tensors, each of shape [B, n_group_agents, hidden_size]
        """
        feat_all = []
        for feat in features:
            feat = self.pool(feat, dim=1)  # pool over agents within group -> [B, hidden]
            feat_all.append(feat)
        # concatnate the features
        feature = torch.cat(feat_all, dim=-1) # [B, G*hidden]
        return self.fn_read(feature)

    def forward(self, x:torch.Tensor, edge_index):
        # a) update the message among agent groups
        adj = self.get_adj(x.device)
        embedding = []
        for idx,fn in zip(self.group_indices, self.message_fn):
            idx_t = torch.tensor(idx, device=x.device, dtype=torch.long)
            x_g = x.index_select(dim=1, index=idx_t)    # [B, n_g, in_dim]
            adj_g = adj.index_select(0, idx_t).index_select(1, idx_t)  # [n_g, n_g]
            h = x_g
            for layer in fn:
                if  isinstance(layer,nn.Linear):
                    h = layer(h) 
                    h = self.active_func(h)    #nn.Linear is not followed with activate function
                else:
                    h = layer(h, adj_g)
            embedding.append(h)
        
        out = self.mlp_out(embedding)
        return out
    
class GNNBase(nn.Module):
    def __init__(
        self,
        args,
        obs_shape: tuple,
        role: str = None,
        cat_self: bool = True,
        attn_internal: bool = False,
    ):
        super(GNNBase, self).__init__()
        # Config flags
        self._use_feature_norm = args.use_feature_normalization
        self._layer_N = args.layer_N
        self._dropout = args.dropout
        self.hidden_size = args.hidden_size
        self._heads = getattr(args, 'heads', 1)
        self._use_orthogonal = args.use_orthogonal
        self._use_ReLU = args.use_ReLU
        self._use_attention = args.use_attention
        
        # for simple_spread
        if args.scenario_name == 'simple_spread':
            self._n_landmarks = args.num_landmarks
            self._n_agents = args.num_agents
            self._n_total = self._n_landmarks + self._n_agents
        # for simple_tag
        if args.scenario_name == 'simple_tag':
            self._n_obstacles = args.num_obstacles
            self._n_good = args.num_good
            self._n_adversaries = args.num_adversaries
            self._n_agents = self._n_good + self._n_adversaries
            self._n_total = self._n_obstacles + self._n_agents

        self._in_dim = 2 # for MPE task
        if args.teamid:
            self._in_dim += 1 
            
        assert not (args.hetero and args.teamid)
        if args.scenario_name == 'simple_spread':
            self.agent_group = [1, self._n_landmarks, self._n_agents -1] # [ego_agent,  landmark, other agents]
        if args.scenario_name == 'simple_tag':
            if role == 'good':
                if self._n_good == 1:
                    if self._n_obstacles == 0:
                        self.agent_group = [1, self._n_adversaries]
                    else:
                        self.agent_group = [1, self._n_obstacles, self._n_adversaries]
                else:
                    if self._n_obstacles == 0:
                        self.agent_group = [1, self._n_adversaries, self._n_good - 1]
                    else:
                        self.agent_group = [1, self._n_obstacles, self._n_adversaries, self._n_good - 1, self._n_good-1]
            elif role == 'adversary':   
                if self._n_obstacles == 0:
                    self.agent_group = [1, self._n_adversaries - 1, self._n_good, self._n_good]
                else:
                    self.agent_group = [1, self._n_obstacles, self._n_adversaries - 1, self._n_good, self._n_good]
            else:
                raise ValueError(f"Unknown role: {role!r}. Valid options are: 'good', 'adversary'.")
            
        if self._use_feature_norm:
            self.feature_norm = nn.LayerNorm(self._in_dim)

        # Intermediate GNN network: always outputs hidden_size
        if args.hetero:
            self.gnn = GNNLayer_Hetero(
                conv_type=args.gnn_type,
                input_dim=self._in_dim, 
                hidden_size=self.hidden_size,
                layer_N=self._layer_N,
                heads=self._heads,
                dropout=self._dropout,
                use_orthogonal=self._use_orthogonal,
                use_ReLU=self._use_ReLU,
                use_attention=self._use_attention,
                agent_groups=self.agent_group,
                read_out='max'
            )     
        else:
            self.gnn = GNNLayer(
                conv_type=args.gnn_type,
                input_dim=self._in_dim,  #
                hidden_size=self.hidden_size,
                layer_N=self._layer_N,
                n_agent=self._n_total,
                dropout=self._dropout,
                use_orthogonal=self._use_orthogonal,
                use_ReLU=self._use_ReLU,
                readout='max'
            )

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        # TODO: in future extension, we use to record \mu and \sigma to recover the normalizaton, which enable the shrink equivariant in our method.
        if self._use_feature_norm:
            x = self.feature_norm(x) 
        return self.gnn(x, edge_index)


class EGNN(nn.Module):
    """
    Assume data.x contains:
      - data.x[:, 2:4] is 2D position u
      - remaining dims are node feature h (you can choose which to keep)
    """
    def __init__(self, x_dim: int, pos_slice=(2, 4), p: int = 64, m: int = 64, n_layers: int = 3, C: float = 1.0):
        super().__init__()
        self.pos_slice = pos_slice

        in_h_dim = x_dim - (pos_slice[1] - pos_slice[0])  # remove pos dims from h
        self.h_emb = nn.Linear(in_h_dim, p)
        self.layers = nn.ModuleList([EGNNLayer(p=p, m=m, hidden=128, C=C) for _ in range(n_layers)])
        self._base_edge_index = None
        self._n_nodes = None

    def _get_base_edge_index(self, n_nodes: int, device: torch.device) -> torch.LongTensor:
        if self._base_edge_index is None or self._n_nodes != n_nodes or self._base_edge_index.device != device:
            self._base_edge_index = make_fully_connected_edge_index(n_nodes, self_loops=False, device=device)
            self._n_nodes = n_nodes
        return self._base_edge_index

    def _build_batched_edge_index(self, base_edge_index: torch.LongTensor, batch_size: int, n_nodes: int) -> torch.LongTensor:
        if batch_size == 1:
            return base_edge_index
        offsets = (torch.arange(batch_size, device=base_edge_index.device) * n_nodes).view(-1, 1, 1)
        edge_index = base_edge_index.view(1, 2, -1) + offsets
        return edge_index.reshape(2, -1)

    def forward(self, x, edge_index=None, return_coords: bool = False):

        s, t = self.pos_slice

        if x.dim() == 2:
            n_nodes = x.size(0)
            base_edge_index = self._get_base_edge_index(n_nodes, x.device)
            if edge_index is None:
                edge_index = base_edge_index

            u = x[:, s:t]  # [N,2] use x[:,2:4] as coordinates
            h_raw = torch.cat([x[:, :s], x[:, t:]], dim=-1)  # remove pos from features
            h = self.h_emb(h_raw)
        elif x.dim() == 3:
            batch_size, n_nodes, _ = x.shape
            base_edge_index = self._get_base_edge_index(n_nodes, x.device)
            if edge_index is None:
                edge_index = self._build_batched_edge_index(base_edge_index, batch_size, n_nodes)
            else:
                if edge_index.max().item() < n_nodes:
                    edge_index = self._build_batched_edge_index(edge_index, batch_size, n_nodes)

            u = x[:, :, s:t].reshape(batch_size * n_nodes, -1)
            h_raw = torch.cat([x[:, :, :s], x[:, :, t:]], dim=-1).reshape(batch_size * n_nodes, -1)
            h = self.h_emb(h_raw)
        else:
            raise ValueError(f"Expected x dim 2 or 3, got {x.dim()}.")

        for layer in self.layers:
            h, u = layer(h, u, edge_index)

        # optional: store u somewhere
        # data.pos = u
        if x.dim() == 3:
            h = h.view(batch_size, n_nodes, -1)
            u = u.view(batch_size, n_nodes, -1)
        if return_coords:
            return h, u
        return h


class E2GN2(nn.Module):
    """
    Pure torch E2GN2 for fixed N and fully-connected edges.
    Input: x [B, N, D], where x[..., 2:4] is 2D position.
    """
    def __init__(
        self,
        args,
        obs_shape: tuple,
        pos_slice=(2, 4),
        p: int = 64,
        p_out: int = 2,
        m: int = 64,
        n_layers: int = 2,
        C: float = 1.0,
        self_loops: bool = False,
    ):
        super().__init__()
        self.N = args.num_agents
        self.D = obs_shape[0]
        self.pos_slice = pos_slice

        s, t = pos_slice
        pos_dim = t - s
        in_h_dim = self.D - pos_dim

        self.h_emb = nn.Linear(in_h_dim, p)
    
        layers = []
        for i in range(n_layers):
            if i == n_layers - 1:
                layers.append(E2GN2Layer(p_in=p, p_out=p, m=m, hidden=64, C=C))
            else:
                layers.append(E2GN2Layer(p_in=p, p_out=p, m=m, hidden=64, C=C))
        self.layers = nn.ModuleList(layers)
        self.out_norm = nn.LayerNorm(p)
        self.out_norm_u = nn.LayerNorm(pos_dim)

        # register edge_index as buffer so it moves with .to(device)
        edge_index = make_fully_connected_edge_index(self.N, self_loops=self_loops, device=None)
        self.register_buffer("edge_index", edge_index)  # [2, E]

    def forward(self, x):
        """
        x: [B, N, D]
        returns: h [B, N, p], u [B, N, 2]
        """

        s, t = self.pos_slice
        x = x.view(-1, self.N, self.D)  # ensure shape is [B, N, D]
        u = x[:, :, s:t]  # [B, N, 2]

        h_raw = torch.cat([x[:, :, :s], x[:, :, t:]], dim=-1)  # [B, N, D-2]
        h = self.h_emb(h_raw)  # [B, N, p]

        for layer in self.layers:
            h, u = layer(h, u, self.edge_index)

        h = self.out_norm(h)
        u = self.out_norm_u(u)
        h = h.view(-1, h.size(-1))  # ensure shape is [B, N, p]
        u = u.view(-1, u.size(-1))  # ensure shape is [B, N, 2]
        # print("h:", h.shape)
        return h,u
