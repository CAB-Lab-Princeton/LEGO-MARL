import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, HeteroConv
from .util import init
from .gnn_layer import GraphConvLayer, GraphomerLayer, MessageFunc, make_group_adjacency

# This is the PyG version, may not work for boosting the speed
class GNNLayer(nn.Module):
    def __init__(
        self,
        conv_type: str,
        input_dim: int,
        hidden_size: int,
        layer_N: int,
        heads: int,
        dropout: float,
        use_orthogonal: bool,
        use_ReLU: bool,
    ):
        super(GNNLayer, self).__init__()
        self._layer_N = layer_N
        self._dropout = dropout
        self._conv_type = conv_type.upper()
        self._heads = heads

        # Activation & init
        self._activation = [nn.LeakyReLU(), nn.ReLU()][use_ReLU]
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        gain = nn.init.calculate_gain(['leaky_relu','relu'][use_ReLU])
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x,0), gain=gain)

        def init_conv(conv):
            # 1) Initialize the internal linear projection
            if hasattr(conv, 'lin') and isinstance(conv.lin, nn.Linear):
                init_method(conv.lin.weight, gain=gain)
                nn.init.constant_(conv.lin.bias, 0.)

            # 2) If it’s a GAT, also init its attention parameters
            if isinstance(conv, GATConv):
                # depending on your PyG version these may be named att, att_l / att_r, etc.
                for att_name in ['att', 'att_l', 'att_r']:
                    if hasattr(conv, att_name):
                        param = getattr(conv, att_name)
                        init_method(param, gain=gain)

            return conv
        
        # Map conv types
        conv_map = {'GAT': GATConv, 'GCN': GCNConv}
        if self._conv_type not in conv_map:
            raise ValueError(f"Unsupported conv_type: {conv_type}")
        Conv = conv_map[self._conv_type]

        # Build layers: all output hidden_size
        self.convs = nn.ModuleList()
        for i in range(layer_N):
            in_c = input_dim if i == 0 else (
                hidden_size * self._heads if self._conv_type == 'GAT' else hidden_size
            )
            is_last = (i == layer_N - 1)
            if self._conv_type == 'GAT':
                if is_last:
                    conv = Conv(in_c, hidden_size, heads=1, concat=False, dropout=dropout)
                else:
                    conv = Conv(in_c, hidden_size, heads=self._heads, concat=True, dropout=dropout)
            else:  # GCN
                conv = Conv(in_c, hidden_size)
                
            # init the linear projection
            conv = init_conv(conv)
            self.convs.append(conv)
        

    def forward(self, x, edge_index) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self._dropout, training=self.training)
            x = conv(x, edge_index)
            if i < self._layer_N - 1:
                x = self._activation(x)
        return x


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
        self.active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        
        self.group_indices = []
        start = 0
        for size in agent_groups:
            indices = list(range(start, start + size))
            self.group_indices.append(indices)
            start += size
            
        self.read_out = read_out
        self.active_func = [nn.Tanh(), nn.ReLU()][use_ReLU]
        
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
            self.register_buffer('adj',make_group_adjacency(agent_groups).to(torch.float32)  # stays on model's device
)

        if read_out == 'avg':
            self.pool = lambda t, dim: torch.mean(t, dim=dim)
        elif read_out == 'max':
            self.pool = lambda t, dim: torch.max(t, dim=dim).values
        else:
            raise NotImplementedError
            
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
        embedding = []
        for idx,fn in zip(self.group_indices, self.message_fn):
            idx_t = torch.tensor(idx, device=x.device, dtype=torch.long)
            x_g = x.index_select(dim=1, index=idx_t)    # [B, n_g, in_dim]
            adj_g = self.adj.index_select(0, idx_t).index_select(1, idx_t)  # [n_g, n_g]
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
        # for simple_tag
        if args.scenario_name == 'simple_tag':
            self._n_obstacles = args.num_obstacles
            self._n_good = args.num_good
            self._n_adversaries = args.num_adversaries
            self._n_agents = self._n_good + self._n_adversaries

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
                    self.agent_group = [1, self._n_good, self._n_adversaries - 1, self._n_good, self._n_good]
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
                heads=self._heads,
                dropout=self._dropout,
                use_orthogonal=self._use_orthogonal,
                use_ReLU=self._use_ReLU,
            )

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor) -> torch.Tensor:
        # TODO: in future extension, we use to record \mu and \sigma to recover the normalizaton, which enable the shrink equivariant in our method.
        if self._use_feature_norm:
            x = self.feature_norm(x) 
        return self.gnn(x, edge_index)
