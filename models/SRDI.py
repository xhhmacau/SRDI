import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, vmap


def disparity(h):
    z = F.normalize(h.transpose(0, 1), dim=-1, eps=1e-6)
    norm = (z.mT @ z).square().sum((-1, -2))
    cross = (z[:-1].mT @ z[1:]).square().sum((-1, -2))
    return (norm[1:] + norm[:-1] - 2 * cross).clamp_min(0.0).sum()


class TSR(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channels, self.heads = cfg.channels, cfg.heads
        C, N = cfg.channels, cfg.num_nodes
        self.norm = nn.LayerNorm(C)
        self.temporal = nn.Linear(C, 3 * C)
        self.pool = nn.Linear(N, 1)
        self.q = nn.Linear(C, C)
        self.kv = nn.Linear(C, 2 * C)
        self.nodes = nn.Parameter(torch.randn(N, cfg.graph_embedding) * 0.1)
        self.w = nn.Linear(C, C, bias=False)

    def forward(self, h):
        N, T, C = h.shape
        HEADS = self.heads
        q, k, v = (
            self.temporal(self.norm(h)).view(N, T, 3, HEADS, C // HEADS).transpose(1, 3).unbind(2)
        )
        z = (((q @ k.mT) / math.sqrt(C // HEADS)).softmax(-1) @ v).transpose(1, 2).reshape(N, T, C)

        global_token = self.pool(z.transpose(0, 2)).transpose(0, 2)
        key, value = self.kv(z).chunk(2, -1)
        scores = (self.q(global_token) * key).sum(-1, keepdim=True) / math.sqrt(C)
        calibrated = scores.softmax(0) * value
        adj = F.relu(self.nodes @ self.nodes.T).softmax(-1)
        return self.w((adj @ calibrated.flatten(1)).reshape(N, T, C))


class Denoise(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        C, N, T = cfg.channels, cfg.num_nodes, cfg.seq_len
        self.input = nn.Sequential(nn.Linear(1, C), nn.LayerNorm(C))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(N, cfg.dispatcher_width),
                    nn.ReLU(),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(cfg.dispatcher_width, N),
                )
                for _ in range(cfg.blocks)
            ]
        )
        self.feature = nn.Parameter(torch.randn(N, cfg.feature_embedding) * 0.1)
        time_half = cfg.time_embedding // 2
        diffusion_half = cfg.diffusion_embedding // 2
        t = torch.arange(T).float()[:, None] / (
            10000 ** (torch.arange(time_half).float() / time_half)
        )
        self.register_buffer(
            "time", torch.stack([t.sin(), t.cos()], -1).view(T, cfg.time_embedding)
        )
        self.register_buffer(
            "step", torch.cat([torch.zeros(diffusion_half), torch.ones(diffusion_half)])
        )
        self.condition = nn.Linear(cfg.time_embedding + cfg.feature_embedding + 2, C)
        self.diffusion = nn.Linear(cfg.diffusion_embedding, C)
        self.inv = TSR(cfg)
        self.var = TSR(cfg)
        self.fusion = nn.Sequential(
            nn.Linear(2 * C, C), nn.ReLU(), nn.Dropout(cfg.dropout), nn.Linear(C, 1)
        )

    def forward(self, noisy, obs, mask, regularize):
        N, T = noisy.shape
        r = self.input(noisy.unsqueeze(-1))
        inv = torch.zeros_like(r)
        disp = r.new_zeros(())
        for block in self.blocks:
            z = block(r.transpose(0, 2)).transpose(0, 2)
            if regularize:
                disp = disp + disparity(z)
            inv = inv + z
            r = r - z
        side = torch.cat(
            [
                self.time.expand(N, -1, -1),
                self.feature[:, None, :].expand(-1, T, -1),
                obs.unsqueeze(-1),
                mask.view(N, 1, 1).expand(-1, T, -1),
            ],
            dim=-1,
        )
        cond = self.condition(side) + self.diffusion(self.step)

        est = self.fusion(torch.cat([self.inv(inv + cond), self.var(r + cond)], -1)).squeeze(-1)
        return est, disp


class SRDI(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.net = Denoise(cfg)
        self.inner_lr = cfg.inner_lr
        self.omega = cfg.omega
        self.adapt_steps = cfg.adapt_steps
        schedule = np.linspace(cfg.beta_start**0.5, cfg.beta_end**0.5, cfg.diffusion_steps)
        self.beta = float(schedule[0]) ** 2

    def forward(self, x, vis, keep=None):
        T = x.size(-1)
        training = self.training
        if not training:
            x = x * vis.unsqueeze(-1)
        b = len(x)
        params = {k: p.unsqueeze(0).expand(b, *p.shape) for k, p in self.net.named_parameters()}

        def inner(p, n, o, m):
            return functional_call(self.net, p, (n, o, m, True))

        def reverse(p, n, o, m):
            return functional_call(self.net, p, (n, o, m, False))[0]

        for i in range(1 if training else self.adapt_steps):
            support = vis if training else keep[:, i]
            target = ((1 - vis) if training else (vis - support)).unsqueeze(-1)
            eps = torch.randn_like(x)
            z = (math.sqrt(1 - self.beta) * x + math.sqrt(self.beta) * eps) * target
            eps_hat, disp = vmap(inner, randomness="different")(
                params, z, x * support.unsqueeze(-1), support
            )
            diff = ((eps_hat - eps).square() * target).sum((1, 2)) / (T * target.sum((1, 2)))
            dcd = diff + self.omega * disp
            grad = torch.autograd.grad(dcd.sum(), tuple(params.values()), create_graph=training)
            with torch.set_grad_enabled(training):
                params = {k: p - self.inner_lr * g for (k, p), g in zip(params.items(), grad)}
            if not training and i + 1 < self.adapt_steps:
                params = {k: p.detach().requires_grad_(True) for k, p in params.items()}
        with torch.set_grad_enabled(training):
            current = torch.randn_like(x) * (1 - vis.unsqueeze(-1))
            eps_hat = vmap(reverse, randomness="different")(
                params, current, x * vis.unsqueeze(-1), vis
            )
            recovered = (current - math.sqrt(self.beta) * eps_hat) / math.sqrt(1 - self.beta)
            filled = torch.where(vis.unsqueeze(-1).bool(), x, recovered)
        return filled, dcd
