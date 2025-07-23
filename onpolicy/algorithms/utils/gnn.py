import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv
from .util import init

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
        self._activation = [nn.ELU(), nn.ReLU()][use_ReLU]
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
        

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor, batch) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self._dropout, training=self.training)
            x = conv(x, edge_index)
            if i < self._layer_N - 1:
                x = self._activation(x)
        return x

class GNNBase(nn.Module):
    def __init__(
        self,
        args,
        obs_shape: tuple,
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
        self._in_dim = 2 # for MPE task
        
        obs_dim = obs_shape[0]
        if self._use_feature_norm:
            self.feature_norm = nn.LayerNorm(obs_dim)

        # Intermediate GNN network: always outputs hidden_size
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

    def forward(self, x: torch.Tensor, edge_index: torch.LongTensor, batch) -> torch.Tensor:
        # if self._use_feature_norm:
        #     x = self.feature_norm(x)
        return self.gnn(x, edge_index, batch)
