"""Run from repo root after extracting archives and building windows."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

out = Path("outputs/chimera07").resolve()
os.chdir(out / "prior/six")
sys.path[:0] = [str(Path.cwd()), str(out / "baseline")]
import run
import temporal

old, (x, v, c, y) = run.data()
g = old.demo_index.values
test = pd.read_csv(out / "windows.csv")
assert test.series.nunique() == 7 and test.demo.nunique() == 18
h = np.load(out / "history.npy")
meta = test[["freeze_end", "tick", "side"]].values


def deep(h, meta):
    h = h.astype(np.float32)
    h[..., :2] /= 1000
    return temporal.ensemble(out / "baseline/outputs", h, meta)


ref = json.loads(Path("../c3/outputs/scores.json").read_text())["source_info"]
for k, r in enumerate(ref[10:], 10):
    z = np.load("../c2/sample/" + r["match"] + "-" + r["map"] + ".npz")
    np.testing.assert_allclose(deep(z["positions"], z["meta"]), old.learned[g == k], atol=2e-6)
print("Deep Sets replay passed", flush=True)
test["deep"] = deep(h, meta)
i, j = np.triu_indices(5, 1)
live = h[:, -1, :, 2] > 0
dist = np.linalg.norm(h[:, :, i, :2] - h[:, :, j, :2], axis=-1).transpose(0, 2, 1) / 1000
ctx = np.c_[test.side, live.sum(1) / 5, test.seconds / 16]
inputs = [torch.tensor(q, dtype=torch.float32) for q in (dist, live[:, i] & live[:, j], ctx)]


@torch.no_grad()
def predict(m, args):
    m.eval()
    return torch.cat([m(*(a[k : k + 256] for a in args)).sigmoid() for k in range(0, len(args[0]), 256)]).numpy()


def scaled(seed, name):
    torch.manual_seed(seed)
    m = run.Net()
    for pre in [True, False]:
        opt = torch.optim.AdamW(m.parameters(), lr=0.002)
        w = 1 / np.bincount(g)[g]
        if not pre:
            w *= g < 10
        batches = np.random.default_rng(seed + 1000 * pre).choice(
            len(g), (1040 if pre and name == "extended" else 200, 64), p=w / w.sum()
        )
        for idx in batches:
            a, b = x[idx], v[idx]
            pred = m(a, b, c[idx], pre)
            if pre:
                target = (a[:, :, 6:] - a[:, :, 5:6]) * 5
                loss = (((pred - target) ** 2).mean(-1) * b).sum() / b.sum()
            else:
                assert (g[idx] < 10).all()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    torch.save(m.state_dict(), out / f"{name}_{seed}.pt")
    return m


names = ["scratch", "ssl", "long", "scaled", "extended"]
for seed in temporal.SEEDS:
    for col, name in enumerate(names):
        if name in ("scaled", "extended"):
            m = scaled(seed, name)
        else:
            m = run.Net()
            m.load_state_dict(torch.load(f"{name}_{seed}.pt", map_location="cpu", weights_only=True))
            ix = g >= 10
            p = predict(m, [a[ix] for a in (x, v, c)])
            np.testing.assert_allclose(p, np.load(f"p{seed}.npy")[ix, col], atol=2e-5)
        test[f"{name}_{seed}"] = predict(m, inputs)
        print(seed, name, "passed", flush=True)
for name in names:
    test[name] = test[[f"{name}_{s}" for s in temporal.SEEDS]].mean(axis=1)
test.to_csv(out / "predictions.csv", index=False)
for label, sub in [
    ("all", test),
    ("late", test[test.seconds >= 12]),
    ("newmaps", test[test["map"].isin(["de_train", "de_nuke", "de_overpass"])]),
    ("full", test[test.full]),
]:
    scores = sub[names + ["deep"]].sub(sub.expanded, axis=0).pow(2).groupby(sub.series).mean()
    scores.to_csv(out / f"{label}.csv")
    print(label, len(sub), len(scores), scores.mean().round(6).to_dict())
    for a, b in [
        ("scratch", "ssl"),
        ("ssl", "scaled"),
        ("deep", "scaled"),
        ("deep", "ssl"),
        ("ssl", "extended"),
        ("deep", "extended"),
    ]:
        diff = (scores[a] - scores[b]).values
        boot = np.random.default_rng(707).choice(diff, (20000, len(diff))).mean(1)
        print(a, b, round(diff.mean(), 6), sum(diff > 0), np.quantile(boot, [0.025, 0.975]))
