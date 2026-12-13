"""Development inputs. No confirmation paths or future data enter make_blocks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/chimera14")
sys.path.insert(0, str(HERE.parent / "chimera12"))
from expand import ROOT, pair
from model import tensors
from terminal import labels


def development():
    folders = [ROOT, ROOT / "extra"]
    d = pd.concat([pd.read_csv(p / "rows.csv") for p in folders], ignore_index=True)
    d["pair"] = d.demo.map(pair)
    h = np.concatenate([np.load(p / "history.npy") for p in folders])
    r = np.load("outputs/chimera13/routes.npy")
    y = labels(d, pd.read_csv(ROOT / "endpoint/labels.csv"), h[:, -1, :, 5] > 0)
    assert (y >= 0).all()
    return d, h, r, y


def make_blocks(d, h, r):
    assert h.shape == (len(d), 17, 10, 14) and r.shape == (len(d), 17, 10, 4)
    now = h[:, -1]
    state = tensors(d, h, "cpu")[0].numpy()
    active = now[:, :, 5] > 0
    alive = active.reshape(-1, 2, 5).sum(2)
    clock = d.seconds.to_numpy()
    obj = now[:, 0, 13]
    duration = np.cumprod(h[:, ::-1, 0, 13], axis=1).sum(1) * 0.5
    phase = [
        clock,
        clock**2,
        clock * obj,
        duration,
        (clock >= 90) * (1 - obj),
        alive[:, 0],
        alive[:, 1],
        alive.min(1),
        alive.max(1),
        alive[:, 0] * alive[:, 1],
        d["round"].to_numpy() % 12,
    ]
    groups = {"state": state, "phase": np.column_stack(phase)}

    def aggregate(v):
        v = v.reshape(-1, 2, 5)
        mask = active.reshape(-1, 2, 5)
        mean = (v * mask).sum(2) / alive
        lo = np.where(mask, v, np.inf).min(2)
        hi = np.where(mask, v, -np.inf).max(2)
        return np.column_stack([mean, lo, hi, mean[:, 0] - mean[:, 1]])

    groups["economy"] = np.column_stack([aggregate(now[:, :, j]) for j in [5, 6, 7, 8]])
    groups["route"] = np.column_stack([aggregate(r[:, -1, :, j]) for j in range(4)])
    groups["pose"] = np.column_stack([aggregate(now[:, :, j]) for j in [0, 1, 2, 4, 10, 11, 12]])
    delta = []
    for lag in [2, 8, 16]:
        old = h[:, -1 - lag]
        moved = np.linalg.norm(now[:, :, :3] - old[:, :, :3], axis=2)
        turn = abs((now[:, :, 3] - old[:, :, 3] + 180) % 360 - 180)
        delta.extend([aggregate(moved), aggregate(turn), aggregate(now[:, :, 5] - old[:, :, 5])])
        delta.extend(aggregate(r[:, -1, :, j] - r[:, -1 - lag, :, j]) for j in [0, 2])
        delta.append(((old[:, :, 5] > 0) & ~active).reshape(-1, 2, 5).sum(2))
    groups["motion"] = np.column_stack(delta)
    return {k: v.astype(np.float32) for k, v in groups.items()}


def main():
    d, h, r, y = development()
    blocks = make_blocks(d, h, r)
    assert all(np.isfinite(x).all() for x in blocks.values())
    np.savez(OUT / "features.npz", **blocks)
    np.save(OUT / "labels.npy", y)
    d.to_csv(OUT / "rows.csv", index=False)
    print({k: v.shape for k, v in blocks.items()})


if __name__ == "__main__":
    main()
