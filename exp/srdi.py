import numpy as np
import torch
from torch import nn

from models import build_forecaster
from models.SRDI import SRDI

from .common import Selection, compile_step, optimizer, progress, scores


def build_joint(cfg, data):
    torch.manual_seed(cfg.seed)
    fore = build_forecaster(cfg, data.adjacency)
    imp = SRDI(cfg).to(cfg.device)
    return nn.ModuleDict({"fore": fore, "imp": imp})


class TaskBatch:
    def __init__(self, cfg, data, split):
        self.cfg = cfg
        self.mean, self.std = data.mean, data.std
        self.split = split
        self.windows = data.train[: cfg.micro_batch].clone()
        self.mask = split.visible[0].repeat(cfg.micro_batch, 1)
        self.pseudo = split.support[0].repeat(cfg.micro_batch, 1, 1)
        self.valid = torch.ones(cfg.micro_batch, device=cfg.device)
        self.denom = torch.full((), float(cfg.batch_size), device=cfg.device)

    def load(self, windows):
        n = len(windows)
        self.windows[:n].copy_(windows)
        self.valid.fill_(1)
        self.valid[n:].zero_()

    def history(self):
        return (self.windows[:, :, : self.cfg.seq_len] - self.mean) / self.std

    def error(self, prediction):
        return prediction * self.std + self.mean - self.windows[:, :, self.cfg.seq_len :]

    def evaluator(self, net):
        net.eval()

        def check():
            x = self.history()
            filled, _ = net.imp(x * self.mask[:, :, None], self.mask, self.pseudo)
            with torch.no_grad():
                err = self.error(net.fore(filled)).double()
                weight = self.mask[:, :, None] * self.valid[:, None, None]
                return torch.stack(
                    [(err.abs() * weight).sum((0, 1)), (err.square() * weight).sum((0, 1))]
                )

        val_step = compile_step(check, (), self.cfg.graphs)

        def evaluate(i):
            self.mask.copy_(self.split.visible[i].expand_as(self.mask))
            self.pseudo.copy_(self.split.support[i].expand_as(self.pseudo))
            total = torch.zeros((2, self.cfg.pred_len), device=self.cfg.device, dtype=torch.float64)
            for w in self.split.windows.split(self.cfg.micro_batch):
                self.load(w)
                total.add_(val_step())
            ae, se = total.unbind()
            return scores(ae, se, len(self.split.windows) * self.cfg.visible)

        return evaluate


def train(cfg, data, val):
    net = build_joint(cfg, data)
    best = Selection()
    params = list(net.parameters())
    opt = optimizer(cfg, params)
    batch = TaskBatch(cfg, data, val)
    accumulators = [torch.zeros_like(p) for p in params]

    def step():
        opt.zero_grad(set_to_none=True)
        filled, dcd = net.imp(batch.history(), batch.mask)
        err = batch.error(net.fore(filled))
        fc = (err.abs() * batch.mask[:, :, None]).sum((1, 2)) / (cfg.visible * cfg.pred_len)
        loss = ((fc + dcd) * batch.valid).sum() / batch.denom
        loss.backward()
        grads = [p.grad for p in params if p.grad is not None]
        torch._foreach_add_([g for p, g in zip(params, accumulators) if p.grad is not None], grads)
        return torch.stack([(fc.detach() * batch.valid).sum(), (dcd.detach() * batch.valid).sum()])

    net.train()
    train_step = compile_step(step, (), cfg.graphs)
    active = [(p, g) for p, g in zip(params, accumulators) if not cfg.graphs or p.grad is not None]
    validate = batch.evaluator(net)
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        torch.manual_seed(cfg.seed + epoch)
        rng = np.random.default_rng(cfg.seed + epoch)
        count = len(data.train)
        ids = torch.tensor(rng.permutation(count), device=cfg.device)
        assignment = data.train_masks[
            torch.tensor(rng.integers(0, cfg.train_subsets, count), device=cfg.device)
        ]
        totals = torch.zeros(2, device=cfg.device)
        for ix in ids.split(cfg.batch_size):
            torch._foreach_zero_(accumulators)
            batch.denom.fill_(len(ix))
            for part in ix.split(cfg.micro_batch):
                batch.load(data.train[part])
                batch.mask[: len(part)].copy_(assignment[part])
                totals.add_(train_step())
            for p, g in active:
                if cfg.graphs or p.grad is not None:
                    p.grad = g
            torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            opt.step()
        net.eval()
        torch.manual_seed(cfg.seed + 100900)
        metrics = torch.stack([validate(i) for i in range(len(val.visible))])
        mae = float(metrics[:, :, 0].mean())
        best.update(epoch, mae, net)
        progress(cfg.backbone, "SRDI", epoch, float(totals[0] / count), mae, best.epoch)
    return best


def evaluate(cfg, data, test, best):
    net = build_joint(cfg, data)
    net.load_state_dict(best.weights)
    net.fore.requires_grad_(False)
    batch = TaskBatch(cfg, data, test)
    score_subset = batch.evaluator(net)
    results = []
    for i in range(len(test.visible)):
        torch.manual_seed(cfg.seed + 100001 + i)
        results.append(score_subset(i))
    return torch.stack(results)
