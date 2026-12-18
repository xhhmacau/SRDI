import argparse
from pathlib import Path

import numpy as np
import torch

from data_provider.ecg5000 import DEFAULT_PATH, ECG5000
from exp import srdi

BACKBONES = ("MTGNN", "ASTGCN", "MSTGCN", "T-GCN")


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="SRDI variable subset forecasting on ECG5000", allow_abbrev=False
    )
    p.add_argument("--backbone", choices=BACKBONES, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--data_path", type=Path, default=DEFAULT_PATH)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--seq_len", type=int, default=12)
    p.add_argument("--pred_len", type=int, default=12)
    p.add_argument("--observed_ratio", type=float, default=0.15)
    p.add_argument("--train_subsets", type=int, default=100)
    p.add_argument("--val_subsets", type=int, default=8)
    p.add_argument("--test_subsets", type=int, default=100)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--inner_lr", type=float, default=1e-3)
    p.add_argument("--omega", type=float, default=1e-4)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--dispatcher_width", type=int, default=64)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--time_embedding", type=int, default=128)
    p.add_argument("--feature_embedding", type=int, default=16)
    p.add_argument("--diffusion_embedding", type=int, default=128)
    p.add_argument("--graph_embedding", type=int, default=24)
    p.add_argument("--diffusion_steps", type=int, choices=(1,), default=1)
    p.add_argument("--beta_start", type=float, default=0.001)
    p.add_argument("--beta_end", type=float, default=0.5)
    p.add_argument("--adapt_steps", type=int, default=2)
    p.add_argument("--pseudo_missing", type=int, default=2)
    p.add_argument("--gcn_depth", type=int, default=2)
    p.add_argument("--mtgnn_layers", type=int, default=3)
    p.add_argument("--node_dim", type=int, default=40)
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--forecast_dropout", type=float, default=0.3)
    p.add_argument("--gcn_blocks", type=int, default=2)
    p.add_argument("--cheb_order", type=int, default=3)
    p.add_argument("--cheb_filters", type=int, default=64)
    p.add_argument("--time_filters", type=int, default=64)
    p.add_argument("--hidden_dim", type=int, default=128)
    cfg = p.parse_args(argv)
    if cfg.device == "cuda":
        cfg.device = "cuda:0"
    cfg.num_nodes = 140
    cfg.visible = int(np.ceil(cfg.num_nodes * cfg.observed_ratio))
    cfg.graphs = cfg.device.startswith("cuda") and not cfg.eager
    if (
        min(
            cfg.train_subsets,
            cfg.val_subsets,
            cfg.test_subsets,
            cfg.epochs,
            cfg.batch_size,
            cfg.micro_batch,
            cfg.adapt_steps,
            cfg.pseudo_missing,
            cfg.heads,
            cfg.seq_len,
            cfg.pred_len,
        )
        < 1
    ):
        p.error("Counts and lengths must be positive.")
    if (
        cfg.visible >= cfg.num_nodes
        or cfg.pseudo_missing * cfg.adapt_steps > cfg.visible
        or cfg.pseudo_missing >= cfg.visible
    ):
        p.error("The visible subset must support disjoint pseudo-missing variables at each step.")
    if cfg.batch_size % cfg.micro_batch or cfg.channels % cfg.heads:
        p.error("The batch size must be divisible by the microbatch size and channels by heads.")
    if cfg.diffusion_embedding % 2 or cfg.time_embedding % 2:
        p.error("Time and diffusion embeddings require even dimensions.")
    if not 0 < cfg.beta_start <= cfg.beta_end < 1:
        p.error("Expected 0 < beta_start <= beta_end < 1.")
    return cfg


def run(cfg):
    if cfg.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu for a CPU run.")
        torch.cuda.set_device(cfg.device)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    data = ECG5000(cfg)
    validation = data.split()
    best = srdi.train(cfg, data, validation)
    test = data.split(test=True)
    metrics = srdi.evaluate(cfg, data, test, best)
    values = metrics.mean(dim=1).cpu().numpy()
    if values.shape != (cfg.test_subsets, 2) or not np.isfinite(values).all():
        raise ValueError("Invalid test metrics")
    mae, rmse = values.mean(axis=0)
    mae_std, rmse_std = values.std(axis=0)
    print(
        f"SRDI | {cfg.backbone} | seed {cfg.seed} | selected epoch {best.epoch} | "
        f"{len(values)} subsets | MAE {mae:.6f} ± {mae_std:.6f} | RMSE {rmse:.6f} ± {rmse_std:.6f}"
    )


if __name__ == "__main__":
    run(parse_args())
