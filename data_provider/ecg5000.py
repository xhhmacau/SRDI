from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch

URL = "https://www.timeseriesclassification.com/aeon-toolkit/ECG5000.zip"
DATA_SHA256 = "f3c8b90b66fccbdd1196fc782d1b546bfce9524524a483d9e028fb9bd9c80e79"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "ECG5000.npy"


def prepare(path=DEFAULT_PATH):
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        archive_path = path.with_suffix(".zip")
        with TemporaryFile() as buffer:
            if archive_path.is_file():
                source = archive_path
            else:
                with urlopen(URL, timeout=120) as response:
                    copyfileobj(response, buffer)
                buffer.seek(0)
                source = buffer
            with ZipFile(source) as archive:
                rows = []
                for split in ("TRAIN", "TEST"):
                    with archive.open(f"ECG5000_{split}.txt") as stream:
                        rows.append(np.loadtxt(stream)[:, 1:])
        values = np.ascontiguousarray(np.vstack(rows) * 10, dtype=np.float32)
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            np.save(handle, values, allow_pickle=False)
            tmp = Path(handle.name)
        if sha256(tmp.read_bytes()).hexdigest() != DATA_SHA256:
            tmp.unlink()
            raise ValueError("The supplied ECG5000 values differ from the reference data.")
        tmp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != DATA_SHA256:
        raise ValueError(f"Unexpected ECG5000 data at {path}. Check the split order and the scale.")
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass
class Split:
    windows: torch.Tensor
    visible: torch.Tensor
    support: torch.Tensor


def draw_subsets(cfg, rng, count):
    visible = np.zeros((count, cfg.num_nodes), dtype=np.float32)
    support = np.zeros_like(visible)
    for i in range(count):
        ids = rng.choice(cfg.num_nodes, cfg.visible, replace=False)
        visible[i, ids] = 1
        support[i, ids[cfg.pseudo_missing :]] = 1
    return visible, support


def adaptation_masks(cfg, visible, first, rng):
    masks = [first]
    for _ in range(1, cfg.adapt_steps):
        next_mask = visible.copy()
        available = np.minimum.reduce(masks)
        for row, candidates in zip(next_mask, available):
            hidden = rng.choice(np.flatnonzero(candidates), cfg.pseudo_missing, replace=False)
            row[hidden] = 0
        masks.append(next_mask)
    return np.stack(masks, axis=1)


class ECG5000:
    def __init__(self, cfg):
        self.cfg = cfg
        self.array = prepare(cfg.data_path)
        train = self.array[:3500]
        self.mean = float(train.mean(dtype=np.float64))
        self.std = float(train.std(dtype=np.float64))
        gram = train.T @ train
        norm = np.sqrt(gram.diagonal()).clip(min=1e-8)
        self.adjacency = gram / norm[:, None] / norm[None, :]
        self.train = self.windows(train)
        n = cfg.train_subsets
        v, k = draw_subsets(cfg, np.random.default_rng(cfg.seed), n + 1 + cfg.test_subsets)
        self.train_masks = torch.tensor(v[:n], device=cfg.device)
        extra, extra_k = draw_subsets(
            cfg, np.random.default_rng(cfg.seed + 10100), cfg.val_subsets - 1
        )
        self.val_masks = np.vstack([v[n], extra]), np.vstack([k[n], extra_k])
        self.test_masks = v[n + 1 :], k[n + 1 :]

    def windows(self, rows):
        length = self.cfg.seq_len + self.cfg.pred_len
        return torch.tensor(rows, device=self.cfg.device).unfold(0, length, 1)

    def split(self, test=False):
        cfg = self.cfg
        visible, first = self.test_masks if test else self.val_masks
        rng = np.random.default_rng(cfg.seed + (10103 if test else 10102))
        support = adaptation_masks(cfg, visible, first, rng)
        rows = self.array[4000:] if test else self.array[3500:4000]
        return Split(
            self.windows(rows),
            torch.tensor(visible, device=cfg.device),
            torch.tensor(support, device=cfg.device),
        )


if __name__ == "__main__":
    array = prepare()
    print(DEFAULT_PATH, array.shape, DATA_SHA256)
