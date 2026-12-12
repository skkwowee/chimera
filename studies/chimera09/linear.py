"""Equal-series ridge logistic benchmarks using no reserved data or downloaded packages."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from frozen import features, maps
from report import events, root, rows, score

torch.set_num_threads(1)
out = root / "linear"
out.mkdir(exist_ok=True)
p = Path("outputs/chimera08")
h = np.concatenate(
    [np.load(f) for f in (p / "archive.npy", Path("outputs/chimera07/history.npy"), p / "history.npy")]
).astype(np.float32)
h[..., :2] /= 1000
e, m, c = features(h, rows[["freeze_end", "tick", "side"]].values)
avg = (e * m[:, :, None]).sum(1) / m.sum(1, keepdim=True)
mx = e.masked_fill(~m.bool()[:, :, None], -torch.inf).amax(1)
mn = e.masked_fill(~m.bool()[:, :, None], torch.inf).amin(1)
clock = torch.tensor(pd.get_dummies(rows.seconds, dtype=float).values, dtype=torch.float32)
ctx = torch.cat([c[:, :2], clock, clock * c[:, :1]], 1)
all_features = torch.cat([ctx, avg, mx, mn], 1).double()
assert torch.isfinite(all_features).all()
y = torch.tensor(rows.expanded.values, dtype=torch.float64)
arc = rows.event.isin(events)


def fit(tr, te, columns, local, reg):
    x = all_features[:, columns]
    a = x[tr]
    center = a.mean(0)
    scale = a.std(0).clamp_min(0.0001)
    z = ((x - center) / scale).clamp(-8, 8)
    z = torch.cat([torch.ones_like(z[:, :1]), z], 1)
    if local:
        z = torch.cat([z] + [z * torch.tensor((rows["map"] == mp).values[:, None]) for mp in maps], 1)
    design = z[tr]
    w = 1 / rows.iloc[tr].groupby("series").series.transform("size").to_numpy()
    w = torch.tensor(w / w.sum(), dtype=torch.float64)
    beta = torch.zeros(design.size(1), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [beta], lr=1, max_iter=350, tolerance_grad=1e-7, tolerance_change=1e-11, line_search_fn="strong_wolfe"
    )

    def objective():
        if time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
            raise SystemExit("cutoff")
        optimizer.zero_grad()
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(design @ beta, y[tr], weight=w, reduction="sum")
            + reg * beta[1:].square().sum() / 2
        )
        loss.backward()
        return loss

    optimizer.step(objective)
    objective()
    assert beta.grad.abs().max() < 1e-4
    return (z[te] @ beta.detach()).sigmoid().numpy()


for mode in ("event", "strict"):
    folds = (
        [(e, None) for e in events + ["external"]]
        if mode == "event"
        else sorted(set(zip(rows.event[arc], rows["map"][arc])))
    )
    predictions = rows.copy()
    for ev, mp in folds:
        tr = np.flatnonzero(arc & (rows.event != ev) & (rows["map"] != mp))
        te = (
            np.flatnonzero((rows.event == ev) & (rows["map"] == mp))
            if mp
            else np.flatnonzero(~arc if ev == "external" else rows.event == ev)
        )
        assert not set(rows.event[tr]) & set(rows.event[te])
        if mp:
            assert not set(rows["map"][tr]) & set(rows["map"][te])
        for name, columns, local, reg in [
            ("context", slice(0, ctx.size(1)), True, 0.001),
            ("shared", slice(None), False, 0.001),
            ("interactions", slice(None), True, 0.001),
            ("stronger", slice(None), True, 0.01),
        ]:
            predictions.loc[te, name] = fit(tr, te, columns, local, reg)
        print(mode, ev, mp, flush=True)
    if mode == "strict":
        predictions = predictions[arc]
    cols = ["context", "shared", "interactions", "stronger"]
    assert predictions[cols].notna().all().all()
    predictions.to_csv(out / f"{mode}.csv.gz", index=False)
    scores = score(predictions, cols)
    scores.loc["archive"] = scores.loc[events].mean()
    scores.to_csv(out / f"{mode}_scores.csv")
    print(scores.to_string(), flush=True)
print("complete")
