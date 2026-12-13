"""Fixed eight-fold tournament study. One output per seed, model and fold."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from model import TeamModel, tensors
from torch.nn import functional as F

ROOT = Path("outputs/chimera12")
SEEDS = [12, 42, 112]
KINDS = ["state", "snapshot", "history", "multi"]


def fit(kind, seed, train, test, inputs, y, actions, factory=TeamModel, export=None):
    torch.manual_seed(seed)
    net = factory(kind).to(y.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    known = actions >= 0
    for _ in range(8):
        if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
            raise SystemExit("deadline")
        for ix in train[torch.randperm(len(train), device=y.device)].split(256):
            pred, aux = net(*(z[ix] for z in inputs))
            loss = F.binary_cross_entropy_with_logits(pred, y[ix])
            if kind in ("multi", "relational", "static_rel"):
                act = F.binary_cross_entropy_with_logits(aux, actions[ix].clamp_min(0), reduction="none")
                loss = loss + 0.5 * (act * known[ix]).sum() / known[ix].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    if export is not None:
        export(net)
    with torch.no_grad():
        logits, aux = net(*(z[test] for z in inputs))
        result = dict(index=test.cpu().numpy(), win=logits.sigmoid().cpu().numpy(), rate=float(y[train].mean()))
        if kind in ("multi", "relational", "static_rel"):
            lab = actions[train]
            result["behavior"] = aux.sigmoid().cpu().numpy()
            result["base"] = (lab.clamp_min(0).sum((0, 1)) / (lab >= 0).sum((0, 1)).clamp_min(1)).cpu().numpy()
        assert all(np.isfinite(v).all() for v in result.values())
        return result


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    rows = pd.read_csv(ROOT / "rows.csv")
    inputs = tensors(rows, np.load(ROOT / "history.npy"), device)
    y = torch.tensor(rows.win.to_numpy(), dtype=torch.float32, device=device)
    actions = torch.tensor(np.load(ROOT / "behavior.npy"), device=device, dtype=torch.float32)
    print(device, len(rows), inputs[0].shape, flush=True)
    out = ROOT / "fits"
    out.mkdir(exist_ok=True)
    for seed in SEEDS:
        for fold in range(8):
            held = rows.fold == fold
            train = torch.as_tensor(np.flatnonzero(~held), device=device)
            test = torch.as_tensor(np.flatnonzero(held), device=device)
            for kind in KINDS:
                p = out / f"{kind}-{seed}-{fold}.npz"
                if p.exists():
                    continue
                start = time.time()
                result = fit(kind, seed, train, test, inputs, y, actions)
                np.savez(p.with_suffix(".tmp.npz"), **result)
                p.with_suffix(".tmp.npz").replace(p)
                print(kind, seed, fold, round(time.time() - start, 2), flush=True)
    print("completed", flush=True)


if __name__ == "__main__":
    main()
