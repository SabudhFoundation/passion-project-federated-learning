"""STGNN model: GAT -> GCN -> GRU -> LayerNorm -> head.
Dense adjacency (no torch-geometric). Head is 'fc', 'taylor' or 'bspline'."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bspline_kan import BSplineKAN
from .taylor_kan import TaylorKAN

class DenseGCN(nn.Module):
    """Graph convolution with a precomputed normalised adjacency."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features)

    def forward(self, x, adj_norm):
        # x: (B, N, F_in), adj_norm: (N, N)
        return self.lin(torch.einsum("ij,bjf->bif", adj_norm, x))

def neighbor_list(adj_mask: torch.Tensor):
    """Dense 0/1 mask (N, N) -> (idx, valid), both (N, D) with D the max degree.

    Row i lists the j with adj_mask[i, j] != 0, padded with index 0 and
    valid = False. DenseGAT with this instead of the mask computes the same
    attention over the same neighbours, without building (B, N, N) tensors.
    """
    nz = adj_mask != 0
    deg = nz.sum(1)
    D = max(int(deg.max().item()), 1)
    order = torch.argsort((~nz).to(torch.int8), dim=1, stable=True)[:, :D]  # neighbours first, in j order
    valid = torch.arange(D, device=adj_mask.device).unsqueeze(0) < deg.unsqueeze(1)
    idx = torch.where(valid, order, torch.zeros_like(order))
    return idx, valid


class DenseGAT(nn.Module):
    """Single-head graph attention, masked to the road-network adjacency.

    adj_mask is either the dense (N, N) mask, or the (idx, valid) neighbour list
    from neighbor_list(). Both give the same attention (same softmax over the same
    neighbours, up to float rounding). The dense form builds (B, N, N) tensors,
    which for the largest LargeST districts (N = 2352) is ~17 GB each at batch 64;
    the neighbour form builds (B, N, D, F) with D the max degree (18 there).
    """

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1):
        super().__init__()
        self.lin = nn.Linear(in_features, out_features, bias=False)
        self.att_src = nn.Parameter(torch.empty(1, 1, out_features))
        self.att_dst = nn.Parameter(torch.empty(1, 1, out_features))
        self.dropout = dropout
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)

    def forward(self, x, adj_mask):
        h = self.lin(x)                       # (B, N, F_out)
        a_src = (h * self.att_src).sum(-1)    # (B, N)
        a_dst = (h * self.att_dst).sum(-1)    # (B, N)
        if isinstance(adj_mask, (tuple, list)):
            idx, valid = adj_mask             # (N, D)
            e = F.leaky_relu(a_src.unsqueeze(2) + a_dst[:, idx], 0.2)   # (B, N, D)
            e = e.masked_fill(~valid.unsqueeze(0), float("-inf"))
            alpha = torch.softmax(e, dim=-1)
            alpha = F.dropout(alpha, self.dropout, self.training)
            return torch.einsum("bnd,bndf->bnf", alpha, h[:, idx])
        # e[b,i,j] = LeakyReLU(a_src[i] + a_dst[j])
        e = F.leaky_relu(a_src.unsqueeze(2) + a_dst.unsqueeze(1), 0.2)
        e = e.masked_fill(adj_mask.unsqueeze(0) == 0, float("-inf"))
        alpha = torch.softmax(e, dim=-1)
        alpha = F.dropout(alpha, self.dropout, self.training)
        return torch.bmm(alpha, h)

class STGNN(nn.Module):
    """GAT -> GCN -> GRU -> LayerNorm -> head."""

    def __init__(
        self,
        n_nodes: int,
        in_features: int = 1,
        gnn_hidden: int = 32,
        gru_hidden: int = 64,
        gru_layers: int = 2,
        gru_dropout: float = 0.2,
        horizon: int = 5,
        head: str = "fc",
        taylor_order: int = 2,
        grid_size: int = 8,
        spline_order: int = 3,
        kan_hidden=(64,),
        fc_dropout: float = 0.1,
    ):
        super().__init__()
        self.n_nodes = n_nodes
        self.horizon = horizon
        self.head_type = head

        self.gat = DenseGAT(in_features, gnn_hidden)
        self.gcn = DenseGCN(gnn_hidden, gnn_hidden)
        self.gru = nn.GRU(
            input_size=gnn_hidden,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(gru_hidden)

        if head == "taylor":
            self.head = TaylorKAN([gru_hidden, *kan_hidden, horizon], order=taylor_order)
        elif head == "bspline":
            self.head = BSplineKAN([gru_hidden, *kan_hidden, horizon],
                                   grid_size=grid_size, spline_order=spline_order)
        elif head == "fc":
            h = kan_hidden[0] if kan_hidden else gru_hidden
            self.head = nn.Sequential(
                nn.Linear(gru_hidden, h),
                nn.SiLU(),
                nn.Dropout(fc_dropout),
                nn.Linear(h, horizon),
            )
        else:
            raise ValueError(f"unknown head: {head!r}")

    def forward(self, x, adj_mask, adj_norm):
        """x: (B, T, N, F_in) -> (B, N, horizon)"""
        B, T, N, Fin = x.shape

        # Spatial encoding, shared across timesteps.
        xs = x.reshape(B * T, N, Fin)
        hs = F.elu(self.gat(xs, adj_mask))
        hs = F.elu(self.gcn(hs, adj_norm))
        C = hs.shape[-1]

        # Temporal encoding, per node.
        hs = hs.reshape(B, T, N, C).permute(0, 2, 1, 3).reshape(B * N, T, C)
        out, _ = self.gru(hs)
        z = self.norm(out[:, -1, :])          # last timestep, (B*N, gru_hidden)

        y = self.head(z)                      # (B*N, horizon)
        return y.reshape(B, N, self.horizon)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def head_params(self) -> int:
        return sum(p.numel() for p in self.head.parameters() if p.requires_grad)


class GRUBaseline(STGNN):
    """GRU -> LayerNorm -> head, with no graph layers: every sensor is forecast from its
    own history alone, with weights shared across sensors. A baseline for how much the
    GAT and GCN add. Same constructor, forward signature and head options as STGNN;
    the adjacency arguments are accepted and ignored.
    """

    def __init__(self, n_nodes: int, in_features: int = 1, gru_hidden: int = 64,
                 gru_layers: int = 2, gru_dropout: float = 0.2, **kwargs):
        super().__init__(n_nodes, in_features=in_features, gru_hidden=gru_hidden,
                         gru_layers=gru_layers, gru_dropout=gru_dropout, **kwargs)
        del self.gat, self.gcn
        self.gru = nn.GRU(
            input_size=in_features,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            batch_first=True,
            dropout=gru_dropout if gru_layers > 1 else 0.0,
        )

    def forward(self, x, adj_mask=None, adj_norm=None):
        """x: (B, T, N, F_in) -> (B, N, horizon)"""
        B, T, N, Fin = x.shape
        xs = x.permute(0, 2, 1, 3).reshape(B * N, T, Fin)
        out, _ = self.gru(xs)
        z = self.norm(out[:, -1, :])
        return self.head(z).reshape(B, N, self.horizon)


MODELS = {"stgnn": STGNN, "gru": GRUBaseline}


def normalise_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric normalisation with self-loops: D^-1/2 (A + I) D^-1/2."""
    a = adj + torch.eye(adj.shape[0], device=adj.device, dtype=adj.dtype)
    deg = a.sum(1)
    dinv = deg.pow(-0.5)
    dinv[torch.isinf(dinv)] = 0.0
    return dinv.unsqueeze(1) * a * dinv.unsqueeze(0)
