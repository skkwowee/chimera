"""Offline five-outcome predictor, fitted after evaluation on all development data."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chimera12"))
from refit import save
from run import OUT, ROOT, SEEDS, load, next_balance, replace, terminal


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    d, _, _, inp, full = load(device)
    route = replace(full, torch.tensor(np.load(OUT / "routes.npy"), device=device))
    endpoint = terminal.labels(d, pd.read_csv(ROOT / "endpoint/labels.csv"), inp[-1].cpu().numpy())
    assert (endpoint >= 0).all()
    target = torch.tensor(endpoint, device=device)
    tr = torch.arange(len(d), device=device)
    ix = torch.tensor(
        np.concatenate([g.index[:20].to_numpy() for _, g in d[d.fold >= 0].groupby("map")]), device=device
    )
    preds = []
    for seed in SEEDS:
        file = OUT / f"route-{seed}.npz"
        p = next_balance.fit("relational", seed, tr, ix, route, target, classes=5, export=partial(save, file))
        preds.append(p)
        print(file, len(tr), flush=True)
    np.savez(OUT / "equivalence.npz", idx=ix.cpu().numpy(), p=np.mean(preds, axis=0))


if __name__ == "__main__":
    main()
