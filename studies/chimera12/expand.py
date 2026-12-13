"""Exploratory transfer using more training maps and a per-player summary of 3D relationships."""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from model import TeamModel, tensors
from score import compare, summarize
from torch import nn
from train import ROOT, SEEDS, fit

DEST = ROOT / "expanded"
KINDS = ["state", "history", "multi", "static_rel", "relational"]


def pair(name):
    return "|".join(sorted(name.rsplit("-", 2)[0].split("-vs-")))


def split(d, fold):
    mask = d.fold == fold
    test = d[mask]
    train = d[~mask & ~d.pair.isin(test.pair)]
    for key in ["series", "pair", "event"]:
        assert set(train[key]).isdisjoint(test[key])
    return train.index.to_numpy(), test.index.to_numpy()


def relations(raw):
    h = torch.as_tensor(raw)
    xyz = h[..., :3]
    active = h[..., 5] > 0
    same = torch.arange(10)[:, None] // 5 == torch.arange(10)[None, :] // 5
    diff = xyz.unsqueeze(-2) - xyz.unsqueeze(-3)
    distance = torch.linalg.vector_norm(diff, dim=-1) / 1500
    feat = []
    for group in [same & ~torch.eye(10, dtype=torch.bool), ~same]:
        mask = group & active.unsqueeze(-2)
        count = mask.sum(-1)
        near = distance.masked_fill(~mask, 5.0).amin(-1)
        mean = (distance * mask).sum(-1) / count.clamp_min(1)
        center = (diff * mask[..., None]).sum(-2) / count.clamp_min(1)[..., None] / 1500
        feat.extend([count / 5, near.clamp_max(3.0), mean, *center.unbind(-1)])
    return torch.stack(feat, -1) * active[..., None]


def make_net(kind):
    if kind in ["relational", "static_rel"]:
        static = kind == "static_rel"
        net = TeamModel("snapshot" if static else "multi")
        net.embed = nn.Sequential(nn.Linear((15 if static else 19) + 12, 32), nn.SiLU())
        return net
    return TeamModel(kind)


def load(device):
    rows = pd.concat([pd.read_csv(folder / "rows.csv") for folder in [ROOT, ROOT / "extra"]], ignore_index=True)
    rows["pair"] = rows.demo.map(pair)

    def data(name):
        return np.concatenate([np.load(folder / name) for folder in [ROOT, ROOT / "extra"]])

    h = data("history.npy")
    a = torch.tensor(data("behavior.npy"), device=device, dtype=torch.float32)
    y = torch.tensor(rows.win.values, device=device, dtype=torch.float32)
    inp = tensors(rows, h, device)
    rel = torch.cat([relations(chunk) for chunk in np.array_split(h, 64)]).to(device)
    c, x, delta, alive = inp
    full = (c, torch.cat([x, rel], -1), delta, alive)
    return rows, y, a, inp, full


def report(d):
    d = d[d.fold >= 0].copy()
    for fold in range(8):
        for kind in KINDS:
            preds = []
            for seed in SEEDS:
                with np.load(DEST / f"{kind}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(z["index"], np.flatnonzero(d.fold == fold))
                    preds.append(z["win"])
            d.loc[d.fold == fold, kind] = np.mean(preds, axis=0)
    assert d[KINDS].notna().all().all()
    d.to_csv(DEST / "predictions.csv", index=False, float_format="%.17g")
    d[KINDS] = d[KINDS].sub(d.win, axis=0) ** 2
    t = summarize(d, KINDS)
    t.to_csv(DEST / "series.csv")
    result = dict(
        brier=t.mean().to_dict(),
        tests={
            a + "_minus_" + b: compare(t, a, b)
            for a, b in [
                ("state", "relational"),
                ("static_rel", "relational"),
                ("multi", "relational"),
                ("state", "history"),
                ("state", "multi"),
            ]
        },
    )
    (DEST / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result)


def main():
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d, y, a, inp, full = load(device)
    print("rows", len(d), flush=True)
    for seed in SEEDS:
        for fold in range(8):
            tr, te = split(d, fold)
            train, test = [torch.tensor(v, device=device) for v in (tr, te)]
            for kind in KINDS:
                if time.time() > float(os.getenv("CHIMERA_DEADLINE", "inf")):
                    raise SystemExit("deadline")
                p = DEST / f"{kind}-{seed}-{fold}.npz"
                if p.exists():
                    continue
                start = time.time()
                result = fit(
                    kind, seed, train, test, full if kind in ["relational", "static_rel"] else inp, y, a, make_net
                )
                np.savez(p.with_suffix(".tmp.npz"), **result)
                p.with_suffix(".tmp.npz").replace(p)
                print(seed, fold, kind, len(tr), len(te), round(time.time() - start, 1), flush=True)
    report(d)


if __name__ == "__main__":
    main()
