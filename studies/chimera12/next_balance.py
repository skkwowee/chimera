"""Exploratory three-class forecast of the next observed five-second team-size swing."""

import json
import os
import time

import numpy as np
import torch
from expand import ROOT, SEEDS, load, make_net, split
from score import compare, summarize
from torch import nn

DEST = ROOT / "balance"
KINDS = ["state", "static_rel", "multi", "relational"]


def targets(d, alive):
    # Drop missing horizons. Never bridge a round boundary or a missing sample.
    complete = d.groupby(["series", "demo", "round"]).seconds.diff(-1).eq(-5).to_numpy()
    i = np.flatnonzero(complete)
    a = alive.reshape(-1, 2, 5).sum(-1)
    balance = a[:, 0] - a[:, 1]
    labels = np.full(len(d), -1, dtype=int)
    labels[i] = np.sign(balance[i + 1] - balance[i]) + 1
    return labels


def fit(kind, seed, tr, te, features, target, export=None, classes=3):
    torch.manual_seed(seed)
    m = make_net(kind)
    m.head[-1] = nn.Linear(48, classes)
    m.to(target.device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.01)
    for _ in range(8):
        if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
            raise SystemExit("deadline")
        for ix in tr[torch.randperm(len(tr), device=target.device)].split(256):
            z, _ = m(*(v[ix] for v in features))
            loss = nn.functional.cross_entropy(z, target[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
    m.eval()
    if export is not None:
        export(m)
    with torch.no_grad():
        z, _ = m(*(v[te] for v in features))
        return z.softmax(1).cpu().numpy()


def report(d, y):
    valid = (d.fold >= 0) & (y >= 0)
    frame = d[valid].copy()
    preds = np.zeros((len(d), len(KINDS), 3))
    for fold in range(8):
        _, te = split(d, fold)
        te = te[y[te] >= 0]
        for k, kind in enumerate(KINDS):
            for seed in SEEDS:
                with np.load(DEST / f"{kind}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(z["idx"], te)
                    preds[te, k] += z["p"] / len(SEEDS)
    p = preds[valid]
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
    labels = y[valid]
    np.savez_compressed(DEST / "held.npz", p=p, idx=frame.index.to_numpy(), labels=labels)
    report = {
        "windows": len(frame),
        "rounds": frame.groupby(["series", "demo", "round"]).ngroups,
        "counts": np.bincount(labels, minlength=3).tolist(),
    }
    for task in ["multiclass", "any_swing", "direction_given_swing"]:
        rows = frame.copy()
        if task == "multiclass":
            loss = ((p - np.eye(3)[labels, None, :]) ** 2).sum(2)
        elif task == "any_swing":
            loss = (p[:, :, 1] - (labels == 1)[:, None]) ** 2
        else:
            eligible = labels != 1
            rows = frame[eligible].copy()
            chance = p[:, :, 2] / (p[:, :, 0] + p[:, :, 2])
            loss = (chance[eligible] - (labels[eligible] == 2)[:, None]) ** 2
        rows[KINDS] = loss
        t = summarize(rows, KINDS)
        report[task] = dict(
            brier=t.mean().to_dict(), comparisons={name: compare(t, name, "relational") for name in KINDS[:-1]}
        )
    (DEST / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, _, _, inp, full = load(device)
    labels = targets(d, inp[-1].cpu().numpy())
    target = torch.tensor(labels, device=device)
    for seed in SEEDS:
        for fold in range(8):
            tr, te = split(d, fold)
            tr, te = [torch.tensor(x[labels[x] >= 0], device=device) for x in [tr, te]]
            for kind in KINDS:
                path = DEST / f"{kind}-{seed}-{fold}.npz"
                if path.exists():
                    continue
                p = fit(kind, seed, tr, te, full if kind in ["static_rel", "relational"] else inp, target)
                assert np.isfinite(p).all()
                np.savez(path.with_suffix(".tmp.npz"), p=p, idx=te.cpu().numpy())
                path.with_suffix(".tmp.npz").replace(path)
                print(seed, fold, kind, len(tr), len(te), flush=True)
    report(d, labels)


if __name__ == "__main__":
    main()
