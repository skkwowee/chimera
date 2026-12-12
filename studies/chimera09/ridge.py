"""Equal-series ridge logistic benchmarks using no reserved data or downloaded packages."""

import itertools
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from frozen import features, maps
from report import events, root, rows, score

torch.set_num_threads(1)
out = root / "ridge"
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


# Select penalty and map interactions on nine inner events only.

options = [(local, reg) for local in (False, True) for reg in (0.001, 0.003, 0.01, 0.03)]
cols = [f"{'map' if local else 'shared'}_{reg}" for local, reg in options]


def fit_split(held):
    tr = np.flatnonzero(arc & ~rows.event.isin(held))
    te = np.flatnonzero(rows.event.isin(held) if held else ~arc)
    assert not set(rows.series[tr]) & set(rows.series[te])
    assert not set(rows.event[tr]) & set(rows.event[te])
    d = rows.iloc[te].copy()
    key = "-".join(str(events.index(q)) for q in held) or "external"
    for name, (local, reg) in zip(cols, options, strict=True):
        path = out / f"fit_{key}_{name}.npy"
        if not path.exists():
            prob = fit(tr, te, slice(None), local, reg)
            tmp = path.with_suffix(".tmp.npy")
            np.save(tmp, prob)
            os.replace(tmp, path)
        d[name] = np.load(path)
    print(time.strftime("%T"), key, flush=True)
    return d


inner = {}
for a, b in itertools.combinations(events, 2):
    sub = fit_split((a, b))
    scores = score(sub, cols)
    inner[a, b] = scores.loc[b]
    inner[b, a] = scores.loc[a]
all_preds = []
choices = []
for event in events:
    others = [inner[event, e] for e in events if e != event]
    best = pd.DataFrame(others).mean().idxmin()
    test = fit_split((event,))
    test["selected"] = test[best]
    choices.append([event, best])
    all_preds.append(test)
heldout = pd.concat(all_preds).sort_index()
old = pd.read_csv(root / "linear/event.csv.gz").iloc[: len(heldout)]
np.testing.assert_allclose(old.interactions, heldout["map_0.001"], atol=1e-9)
np.testing.assert_allclose(old.stronger, heldout["map_0.01"], atol=1e-9)
ext = fit_split(())
winner = score(heldout, cols).mean().idxmin()
ext["selected"] = ext[winner]
choices.append(["external", winner])
pd.DataFrame(choices, columns=["event", "winner"]).to_csv(out / "choices.csv", index=False)
full = pd.concat([heldout, ext])
full.to_csv(out / "predictions.csv.gz", index=False)
tables = []
for b in range(5):
    ref = pd.read_csv(root / "motion" / f"event_{b}.csv.gz")
    pd.testing.assert_frame_equal(ref[rows.columns], full[rows.columns])
    full["neural"] = ref.motion_960
    full["blend"] = (full.neural + full.selected) / 2
    tables.append(score(full, cols + ["selected", "neural", "blend"]))
t = sum(tables) / len(tables)
t.loc["archive"] = t.loc[events].mean()
t.to_csv(out / "scores.csv")
print(t[["selected", "neural", "blend"]].to_string())
print("complete")
