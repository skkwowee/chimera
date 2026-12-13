"""Matched recurrent models for a single geometry ablation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from geometry import OUT, ROOT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera12"))
import next_balance
import terminal
import train
from expand import SEEDS, load, make_net, split


def replace(full, features):
    c, x, delta, live = full
    assert x.shape[-1] == 27 and features.shape == (*x.shape[:-1], 4)
    # First 15 features describe a player, followed by two sets of
    # count, minimum, mean and three relative centroid coordinates.
    x = x.clone()
    x[..., [16, 17, 22, 23]] = features
    return c, x, delta, live


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, y, a, inp, full = load(device)
    route = replace(full, torch.tensor(np.load(OUT / "routes.npy"), device=device))
    endpoint = terminal.labels(d, pd.read_csv(ROOT / "endpoint/labels.csv"), inp[-1].cpu().numpy())
    assert (endpoint >= 0).all()
    target = torch.tensor(endpoint, device=device)
    for seed in SEEDS:
        for fold in range(8):
            tr, te = split(d, fold)
            tr, te = [torch.tensor(v, device=device) for v in (tr, te)]
            for task in ["win", "endpoint"]:
                p = OUT / f"{task}-{seed}-{fold}.npz"
                if p.exists():
                    continue
                if task == "win":
                    result = train.fit("relational", seed, tr, te, route, y, a, make_net)
                else:
                    prob = next_balance.fit("relational", seed, tr, te, route, target, classes=5)
                    result = dict(index=te.cpu().numpy(), p=prob)
                assert all(np.isfinite(v).all() for v in result.values())
                np.savez(p.with_suffix(".tmp.npz"), **result)
                p.with_suffix(".tmp.npz").replace(p)
                print(task, seed, fold, len(tr), len(te), flush=True)


if __name__ == "__main__":
    main()
