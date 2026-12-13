"""Fit offline research weights on all available rounds after cross-validation."""

from functools import partial

import next_balance
import numpy as np
import torch
import train
from expand import ROOT, SEEDS, load, make_net

OUT = ROOT / "refit"


def save(path, net):
    np.savez_compressed(path, **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, y, a, inp, full = load(device)
    tr = torch.arange(len(d), device=device)
    labels = next_balance.targets(d, inp[-1].cpu().numpy())
    target = torch.tensor(labels, device=device)
    keep = tr[target >= 0]
    sample = keep[:64]
    outputs = []
    for seed in SEEDS:
        for kind in ["state", "relational", "balance"]:
            path = OUT / f"{kind}-{seed}.npz"
            export = partial(save, path)
            if kind == "balance":
                p = next_balance.fit("relational", seed, keep, sample, full, target, export=export)
            else:
                z = train.fit(kind, seed, tr, sample, inp if kind == "state" else full, y, a, make_net, export=export)
                p = z["win"][:, None] if kind == "state" else z["behavior"].reshape(len(sample), -1)
            outputs.append(p)
            print(path, p.shape, flush=True)
    np.savez(OUT / "check.npz", idx=sample.cpu().numpy(), p=np.concatenate(outputs, axis=1))


if __name__ == "__main__":
    main()
