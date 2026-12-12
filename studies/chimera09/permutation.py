"""Negative controls with map labels shuffled among demos within events. Run at repo root."""

import copy
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from temporal import Predictor, transform
from torch import nn

ROOT = Path("outputs/chimera09/permutation")
ROOT.mkdir(exist_ok=True, parents=True)
LOCK = (ROOT / "lock").open("w")
fcntl.flock(LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
STOP = int(os.environ.get("CHIMERA_DEADLINE", "1797093960"))
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_num_interop_threads(1)
maps = ["de_mirage", "de_inferno", "de_dust2", "de_ancient"]
kinds = ["shared", "offset", "heads"]
steps = [240, 480, 960]
blocks = [[17, 41, 83], [109, 137, 173], [191, 223, 251], [269, 307, 347], [379, 401, 433]]


def log(*args):
    print(time.strftime("%F %T"), *args, flush=True)


def data(folder, key):
    p = Path("outputs") / folder
    d = pd.read_csv(p / f"{key}.csv")
    h = np.load(p / ("archive.npy" if key == "archive" else "history.npy")).astype(np.float32)
    h[..., :2] /= 1000
    return d, h


log("loading")
d, h = data("chimera08", "archive")
events = sorted(d.event.unique())
assert len(events) == 10 and d.groupby("series").event.nunique().max() == 1
n = len(d)
frames = [d]
hist = [h]
for folder, name in [("chimera07", "Budapest"), ("chimera08", "StarSeries")]:
    ext, histories = data(folder, "windows")
    ext["event"] = name
    frames.append(ext)
    hist.append(histories)
allrows = pd.concat(frames, ignore_index=True)
assert len(allrows) == 43784
X = transform(np.concatenate(hist), allrows[["freeze_end", "tick", "side"]].values)
M = torch.tensor([maps.index(m) if m in maps else 4 for m in allrows["map"]])
Y = torch.tensor(d.expanded.values, dtype=torch.float32)
E = np.array([events.index(e) for e in d.event])
allrows[["event", "series", "map", "seconds", "side", "expanded", "freeze_end", "tick"]].to_csv(
    ROOT / "rows.csv", index=False
)
(ROOT / "events.json").write_text(json.dumps(events, indent=2))


class Model(Predictor):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "heads":
            self.local = nn.ModuleList([copy.deepcopy(self.head) for _ in maps])
        if kind == "offset":
            self.bias = nn.Parameter(torch.zeros(4))

    def forward(self, e, v, c, m):
        z = self.encoder(e)
        avg = (z * v[:, :, None]).sum(1) / v.sum(1, keepdim=True)
        mx = z.masked_fill(~v.bool()[:, :, None], -torch.inf).amax(1)
        feats = torch.cat([avg, mx, c], 1)
        base = self.head(feats).flatten()
        if self.kind == "heads":
            local = torch.cat([layer(feats) for layer in self.local], 1)
            chosen = torch.cat([local, base[:, None]], 1).gather(1, m[:, None]).flatten()
            return base, chosen
        if self.kind == "offset":
            return base + torch.cat([self.bias, self.bias.new_zeros(1)])[m], None
        return base, None


def fit(held, kind, seed, path):
    train = np.flatnonzero(~np.isin(E, held))
    test = np.flatnonzero(np.isin(E, held)) if held else np.arange(n, len(allrows))
    assert not set(d.series.iloc[train]) & set(d.series.iloc[test] if held else [])
    seen = torch.isin(M, torch.unique(M[train]))
    mid = torch.where(seen, M, 4)
    _, groups, counts = np.unique(d.series.values[train], return_inverse=True, return_counts=True)
    w = 1 / counts[groups]
    batches = np.random.default_rng(seed).choice(train, (max(steps), 192), p=w / w.sum())
    torch.manual_seed(seed)
    model = Model(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    lossfn = nn.BCEWithLogitsLoss()
    preds = []
    for step, idx in enumerate(batches, 1):
        if step % 80 == 0 and time.time() >= STOP:
            raise SystemExit("Morning cutoff")
        a, b = model(*(q[idx] for q in X), mid[idx])
        loss = lossfn(a, Y[idx])
        if b is not None:
            loss = (loss + lossfn(b, Y[idx])) / 2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in steps:
            with torch.no_grad():
                scores = []
                for ids in np.array_split(test, max(1, len(test) // 512 + 1)):
                    a, b = model(*(q[ids] for q in X), mid[ids])
                    scores.append(torch.stack([a.sigmoid(), (a if b is None else b).sigmoid()]))
                preds.append(torch.cat(scores, 1).numpy())
    assert np.isfinite(preds).all()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=test, p=preds)
    os.replace(tmp, path)


# Each permutation leaves demo counts per map and event unchanged.
# Evaluation also uses permuted identifiers, with zero transfer of labels across folds.
source = M[:n].numpy().copy()
demos = d.drop_duplicates("demo_index").sort_values("demo_index")
assert np.array_equal(demos.demo_index, np.arange(52))
for rep in range(41):
    rng = np.random.default_rng(9009 + rep)
    perm = source[demos.index].copy()
    if rep:
        for ev in events:
            ix = np.flatnonzero(demos.event == ev)
            perm[ix] = rng.permutation(perm[ix])
    M = torch.from_numpy(perm[d.demo_index.to_numpy()])
    for ev in range(10):
        np.testing.assert_array_equal(np.unique(source[ev == E]), np.unique(M.numpy()[ev == E]))
    pred = np.full((n, 2), np.nan)
    for ev in range(10):
        out = []
        for seed in blocks[0]:
            path = ROOT / f"{rep}_{ev}_{seed}.npz"
            if not path.exists():
                fit((ev,), "heads", seed, path)
            with np.load(path) as z:
                idx = z["ids"]
                np.testing.assert_array_equal(idx, np.flatnonzero(ev == E))
                out.append(z["p"][-1].T)
        pred[idx] = np.mean(out, axis=0)
    assert np.isfinite(pred).all()
    if rep == 0:
        ref = pd.read_csv(ROOT.parent / "predictions_0.csv.gz").iloc[:n]
        np.testing.assert_allclose(pred[:, 1], ref.heads_960, atol=2e-6)
    err = pd.DataFrame((pred - d.expanded.to_numpy()[:, None]) ** 2, columns=["base", "local"])
    scores = err.groupby([d.event, d.series]).mean().groupby(level=0).mean()
    scores.to_csv(ROOT / f"scores_{rep}.csv")
    log("replicate", rep, scores.mean().to_dict())
log("complete")
