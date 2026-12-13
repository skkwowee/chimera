"""Full-data refit of the five-class forecast for offline replay."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from expand import SEEDS, load
from next_balance import fit
from refit import OUT, save
from terminal import DEST, labels


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, _, _, inp, full = load(device)
    y = labels(d, pd.read_csv(DEST / "labels.csv"), inp[-1].cpu().numpy())
    tr = torch.tensor(np.flatnonzero(y >= 0), device=device)
    target = torch.tensor(y, device=device)
    idx = torch.tensor(np.linspace(0, (d.fold >= 0).sum() - 1, 128, dtype=int), device=device)
    predictions = []
    for seed in SEEDS:
        path = OUT / f"endpoint-{seed}.npz"
        p = fit("relational", seed, tr, idx, full, target, export=partial(save, path), classes=5)
        predictions.append(p)
        print(path, len(tr), len(idx), flush=True)
    np.savez(OUT / "endpoint_check.npz", idx=idx.cpu().numpy(), p=np.mean(predictions, axis=0))


if __name__ == "__main__":
    main()
