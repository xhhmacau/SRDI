import math
from dataclasses import dataclass

import torch


@dataclass
class Selection:
    epoch: int = 0
    mae: float = math.inf
    weights: dict = None

    def update(self, epoch, mae, model):
        if not math.isfinite(mae):
            raise FloatingPointError(f"Nonfinite validation MAE at epoch {epoch}")
        if mae < self.mae:
            self.epoch = epoch
            self.mae = mae
            self.weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def optimizer(cfg, params):
    return torch.optim.Adam(
        params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=cfg.device.startswith("cuda")
    )


def compile_step(fn, inputs, graphs):
    if not graphs:
        return lambda: fn(*inputs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*inputs)

    def call():
        graph.replay()
        return out

    return call


def scores(absolute, squared, n):
    return torch.stack([absolute / n, (squared / n).sqrt()], dim=-1)


def progress(name, stage, epoch, train_loss, val_mae, selected):
    print(
        f"{name} {stage} | epoch {epoch:3d} | train MAE {train_loss:.5f} | validation MAE {val_mae:.5f} | best epoch {selected}",
        flush=True,
    )
