import numpy as np
from torch import nn

from .ASTGCN import make_ASTGCN
from .MSTGCN import make_MSTGCN
from .MTGNN import gtnet
from .TGCN import TGCN


class _Adapter(nn.Module):
    def __init__(self, net, n, seq_len):
        super().__init__()
        self.net = net
        self.n = n
        self.seq_len = seq_len

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.n, self.seq_len):
            raise ValueError(f"Expected [B,{self.n},{self.seq_len}], got {tuple(x.shape)}")
        return self.net(x.unsqueeze(1)).squeeze(-1).transpose(1, 2).contiguous()


def build_forecaster(cfg, adj):
    name, device = cfg.backbone, cfg.device
    adj = np.asarray(adj, dtype=np.float32)
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or not adj.size or not np.isfinite(adj).all():
        raise ValueError("Expected a nonempty finite square adjacency matrix")
    adj = (adj + adj.T) * 0.5
    n = adj.shape[0]
    if name == "MTGNN":
        net = gtnet(
            True,
            True,
            cfg.gcn_depth,
            n,
            device,
            subgraph_size=cfg.top_k,
            node_dim=cfg.node_dim,
            in_dim=1,
            dropout=cfg.forecast_dropout,
            layers=cfg.mtgnn_layers,
            seq_length=cfg.seq_len,
            out_dim=cfg.pred_len,
        )
    elif name in ("ASTGCN", "MSTGCN"):
        options = (
            device,
            cfg.gcn_blocks,
            1,
            cfg.cheb_order,
            cfg.cheb_filters,
            cfg.time_filters,
            1,
            adj,
            cfg.pred_len,
            cfg.seq_len,
        )
        net = make_ASTGCN(*options, n) if name == "ASTGCN" else make_MSTGCN(*options)
    elif name == "T-GCN":
        net = TGCN(cfg.pred_len, adj, cfg.hidden_dim)
    else:
        raise ValueError(name)
    return _Adapter(net, n, cfg.seq_len).to(device)
