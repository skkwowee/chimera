"""Pre-specified evaluation using frozen weights. Verify archived replay first."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from frozen import Forecaster, features, maps
from report import blocks, root
from temporal import Predictor

out = root / "replication"
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
arms = ["shared", "heads", "padded", "motion", "speed", "relative"]
orig = ["de_mirage", "de_inferno", "de_dust2", "de_ancient"]


@torch.no_grad()
def predict(data, h, check=False):
    h = h.astype(np.float32)
    h[..., :2] /= 1000
    x, v, c = features(h, data[["freeze_end", "tick", "side"]].values)
    outputs = []
    for b, seeds in enumerate(blocks):
        frame = data.copy()
        for kind in arms:
            old = kind in ["heads", "shared"]
            order = orig if old else maps
            ids = torch.tensor([order.index(q) if q in order else 4 for q in data["map"]])
            edge = x[:, :, :17] if old else x.clone()
            if kind == "padded":
                edge[:, :, 17:] = 0
            if kind == "speed":
                edge[:, :, 33:] = 0
            if kind == "relative":
                edge[:, :, 17:33] = 0
            preds = []
            for seed in seeds:
                path = (
                    root / f"b{b}_external_{kind}_{seed}.960.pt"
                    if old
                    else root / "motion" / f"event_10_{kind}_{seed}.pt"
                )
                net = Predictor() if kind == "shared" else Forecaster(17 if old else 49)
                net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
                net.eval()
                pieces = []
                for j in np.array_split(np.arange(len(frame)), 1 + len(frame) // 512):
                    args = (edge[j], v[j], c[j])
                    logits = net(*args) if kind == "shared" else net(*args, ids[j])[:, 1]
                    pieces.append(logits.sigmoid().numpy())
                prob = np.concatenate(pieces)
                if check:
                    saved = np.load(
                        path.with_name(f"b{b}_external_{kind}_{seed}.npz") if old else path.with_suffix(".npz")
                    )["p"]
                    np.testing.assert_allclose(prob, saved[-1, 1] if old else saved[-1], atol=2e-6)
                preds.append(prob)
            frame[kind] = np.mean(preds, axis=0)
        frame["block"] = b
        outputs.append(frame)
    return pd.concat(outputs, ignore_index=True)


paths = [Path("outputs/chimera07"), Path("outputs/chimera08")]
predict(
    pd.concat([pd.read_csv(q / "windows.csv") for q in paths], ignore_index=True),
    np.concatenate([np.load(q / "history.npy") for q in paths]),
    check=True,
)
print("All 90 checkpoints match the archived predictions", flush=True)
d = pd.read_csv(out / "windows.csv")
assert set(d.series) == {int(r["match"]) for r in json.loads((out / "cohort.json").read_text())}
assert d.series.nunique() == d.demo.nunique() == 23
r = predict(d, np.load(out / "history.npy"))
r.to_csv(out / "predictions.csv.gz", index=False)
results = []
for name, g in [
    ("all", r),
    ("known", r[r["map"].isin(maps)]),
    ("unseen", r[~r["map"].isin(maps)]),
    ("early", r[r.seconds <= 10]),
    ("late", r[r.seconds >= 12]),
    ("sparse", r[r.seconds.isin([4, 14, 24])]),
    ("full", r[r.full]),
]:
    err = g[arms].sub(g.expanded, axis=0).pow(2)
    scores = err.groupby([g.series, g.block]).mean().groupby(level=0).mean()
    scores.to_csv(out / f"{name}.csv")
    for a, b in [("padded", "motion"), ("shared", "heads")]:
        diff = (scores[a] - scores[b]).values
        boot = np.random.default_rng(912).choice(diff, (20000, len(diff))).mean(1)
        results.append(
            [
                name,
                len(g) // len(blocks),
                len(diff),
                a,
                b,
                scores[a].mean(),
                scores[b].mean(),
                sum(diff > 0),
                diff.mean(),
                *np.quantile(boot, [0.025, 0.975]),
            ]
        )
    if name == "all":
        print(scores.mean())
table = pd.DataFrame(
    results,
    columns=[
        "subset",
        "windows",
        "series",
        "baseline",
        "challenger",
        "ref",
        "score",
        "wins",
        "gain",
        "lower",
        "upper",
    ],
)
table.to_csv(out / "results.csv", index=False)
print(table.round(6).to_string(index=False))
