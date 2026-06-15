import torch
import torch.nn as nn
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import remove_self_loops

class EGNNLayer(MessagePassing):
    def __init__(self, p: int, m: int = 64, hidden: int = 128, C: float = 1.0, aggr="add"):
        super().__init__(aggr=aggr)
        self.C = C

        # phi_e: R^(2p+1) -> R^m
        self.phi_e = nn.Sequential(
            nn.Linear(2 * p + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, m),
            nn.SiLU(),
        )
        # phi_u: R^m -> R
        self.phi_u = nn.Sequential(
            nn.Linear(m, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        # phi_h: R^(p+m) -> R^p
        self.phi_h = nn.Sequential(
            nn.Linear(p + m, hidden),
            nn.SiLU(),
            nn.Linear(hidden, p),
        )

    def forward(self, h, u, edge_index):
        edge_index, _ = remove_self_loops(edge_index)  # match j != i

        # (2) u update: u_i <- u_i + C * sum_j (u_i-u_j)*phi_u(m_ij)
        du = self.propagate(edge_index, h=h, u=u, mode="coord", dim_size=h.size(0))
        u = u + self.C * du

        # (3) h update: m_i = sum_j m_ij, h_i <- phi_h([h_i, m_i])
        m_i = self.propagate(edge_index, h=h, u=u, mode="feat", dim_size=h.size(0))
        h = self.phi_h(torch.cat([h, m_i], dim=-1))
        return h, u

    def message(self, h_i, h_j, u_i, u_j, mode):
        # (1) m_ij = phi_e(h_i, h_j, ||u_i-u_j||^2)
        rel = u_i - u_j
        dist2 = (rel * rel).sum(dim=-1, keepdim=True)
        m_ij = self.phi_e(torch.cat([h_i, h_j, dist2], dim=-1))  # [E, m]

        if mode == "coord":
            return rel * self.phi_u(m_ij)   # [E, 2]
        else:
            return m_ij                     # [E, m]



def make_fully_connected_edge_index(N: int, self_loops: bool = False, device=None):
    """
    Return edge_index [2, E] with directed edges j -> i.
    If self_loops=False, excludes i==j.
    """
    i = torch.arange(N, device=device)
    src = i.repeat_interleave(N)      # j
    dst = i.repeat(N)                 # i
    if not self_loops:
        mask = src != dst
        src, dst = src[mask], dst[mask]
    return torch.stack([src, dst], dim=0)  # [2, E]


def segment_sum(data, dst_index, N):
    """
    data: [B, E, C]
    dst_index: [E] (0..N-1)
    return: [B, N, C]
    """
    B, E, C = data.shape
    out = data.new_zeros(B, N, C)
    idx = dst_index.view(1, E, 1).expand(B, E, C)   # [B,E,C]
    out.scatter_add_(dim=1, index=idx, src=data)
    return out


class E2GN2Layer(nn.Module):
    """
    E2GN2 single layer:
      m_ij = phi_e(h_i, h_j, ||u_i-u_j||^2)
      m_i  = sum_j m_ij
      u_i' = u_i * phi_u2(m_i) + C * sum_j (u_i-u_j) * phi_u(m_ij)
      h_i' = phi_h([h_i, m_i])
    """
    def __init__(self, p_in: int, p_out: int | None = None, m: int = 64, hidden: int = 128, C: float = 1.0):
        super().__init__()
        self.C = C
        if p_out is None:
            p_out = p_in
        self.p_in = p_in
        self.p_out = p_out

        self.phi_e = nn.Sequential(
            nn.Linear(2 * p_in + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, m),
            nn.SiLU(),
        )
        self.phi_u = nn.Sequential(
            nn.Linear(m, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.phi_u2 = nn.Sequential(
            nn.Linear(m, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        self.phi_h = nn.Sequential(
            nn.Linear(p_in + m, hidden),
            nn.SiLU(),
            nn.Linear(hidden, p_out),
        )

    def forward(self, h, u, edge_index):
        """
        h: [B, N, p_in]
        u: [B, N, d] (d=2 here)
        edge_index: [2, E] (src=j, dst=i)
        """
        src, dst = edge_index  # [E], [E]
        B, N, _ = h.shape

        h_j = h[:, src, :]   # [B, E, p_in]
        h_i = h[:, dst, :]   # [B, E, p_in]
        u_j = u[:, src, :]   # [B, E, d]
        u_i = u[:, dst, :]   # [B, E, d]

        rel = u_i - u_j                                      # [B, E, d]
        dist2 = (rel * rel).sum(dim=-1, keepdim=True)        # [B, E, 1]

        m_ij = self.phi_e(torch.cat([h_i, h_j, dist2], dim=-1))  # [B, E, m]

        # m_i = sum_j m_ij
        m_i = segment_sum(m_ij, dst, N)                      # [B, N, m]

        # du = sum_j (u_i-u_j) * phi_u(m_ij)
        gate = self.phi_u(m_ij)                              # [B, E, 1]
        du_edge = rel * gate                                 # [B, E, d]
        du = segment_sum(du_edge, dst, N)                    # [B, N, d]

        # u' = u * phi_u2(m_i) + C * du
        scale = self.phi_u2(m_i)                             # [B, N, 1]
        u = u * scale + self.C * du                          # [B, N, d]

        # h' = phi_h([h, m_i])
        h = self.phi_h(torch.cat([h, m_i], dim=-1))           # [B, N, p_out]
        return h, u


