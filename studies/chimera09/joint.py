"""Test complementary movement supervision at identical update budgets."""

import copy
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from report import blocks, events, root, rows
from temporal import transform
from torch import nn

out = root / "joint"
out.mkdir(exist_ok=True)
lock = (out / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def deadline():
    if time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
        raise SystemExit("cutoff")


deadline()
archive = rows.event.isin(events).to_numpy(copy=True)
p = Path("outputs/chimera08")
src = Path("outputs/chimera07/prior")
fields = ["freeze_end", "tick", "side"]


def labels():
    records = json.loads((src / "c3/outputs/scores.json").read_text())["source_info"] + json.loads(
        (src / "stage2/ancient/manifest.json").read_text()
    )
    changes = []
    for k, r in enumerate(records):
        path = src / (f"c2/sample/{r['match']}-{r['map']}.npz" if k < 44 else f"stage2/ancient/{k - 44:02}.npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == r.get("compressed_sha", r.get("cache_sha"))
        with np.load(path) as z:
            hist = z["positions"]
            ii, jj = np.triu_indices(5, 1)
            live = hist[:, -1, :, 2] > 0
            keep = live[:, ii] & live[:, jj]

            def spread(q, mask=keep, a=ii, b=jj):
                return (np.linalg.norm(q[:, a] - q[:, b], axis=-1) * mask).sum(1) / mask.sum(1)

            changes.append(spread(z["future"]) - spread(hist[:, -1, :, :2]))
    delta = np.concatenate(changes)
    np.testing.assert_array_equal(delta > 100, rows.expanded[archive])
    extra = pd.concat([pd.read_csv("outputs/chimera07/windows.csv"), pd.read_csv(p / "windows.csv")], ignore_index=True)
    np.testing.assert_array_equal(extra[fields + ["expanded"]], rows.loc[~archive, fields + ["expanded"]])
    vals = np.r_[delta < -100, extra.contracted.to_numpy()].astype(int)
    assert not ((vals == 1) & (rows.expanded == 1)).any()
    np.save(out / "contracted.npy", vals)


if not (out / "contracted.npy").exists():
    labels()
rows = rows.copy()
rows["contracted"] = np.load(out / "contracted.npy")
rows["neutral"] = 1 - rows.expanded - rows.contracted
h = np.concatenate(
    [np.load(q) for q in [p / "archive.npy", Path("outputs/chimera07/history.npy"), p / "history.npy"]]
).astype(np.float32)
h[..., :2] /= 1000
x = transform(h, rows[fields].values)
maps = ["de_mirage", "de_inferno", "de_dust2", "de_ancient"]
m = torch.tensor([maps.index(q) if q in maps else 4 for q in rows["map"]])
tasks = ["expanded", "contracted", "neutral"]
target = torch.tensor(rows[tasks].values, dtype=torch.float32)
assert (target.sum(1) == 1).all()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(17, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(67, 32), nn.SiLU(), nn.Linear(32, 3))
        self.local = nn.ModuleList([copy.deepcopy(self.head) for _ in maps])

    def forward(self, e, v, c, idx):
        z = self.encoder(e)
        avg = (z * v[:, :, None]).sum(1) / v.sum(1, keepdim=True)
        mx = z.masked_fill(~v.bool()[:, :, None], -torch.inf).amax(1)
        f = torch.cat([avg, mx, c], 1)
        base = self.head(f)
        local = torch.stack([layer(f) for layer in self.local] + [base], 1)
        return torch.stack([base, local[torch.arange(len(f)), idx]], 1)


steps = [240, 480, 960]
kinds = ["expanded", "contracted", "neutral", "multilabel", "categorical"]


def fit(tr, te, kind, seed, file):
    deadline()
    assert not set(rows.event[tr]) & set(rows.event[te])
    assert not set(rows.series[tr]) & set(rows.series[te])
    mid = torch.where(torch.isin(m, torch.unique(m[tr])), m, 4)
    _, group, counts = np.unique(rows.series.values[tr], return_counts=True, return_inverse=True)
    w = 1 / counts[group]
    batches = np.random.default_rng(seed).choice(tr, (960, 192), p=w / w.sum())
    torch.manual_seed(seed)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    preds = []
    for step, idx in enumerate(batches, 1):
        if step % 80 == 0:
            deadline()
        logits = net(*(q[idx] for q in x), mid[idx])
        y = target[idx, None, :].expand_as(logits)
        if kind == "categorical":
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten(0, 1))
        else:
            part = tasks.index(kind) if kind in tasks else slice(None)
            loss = nn.functional.binary_cross_entropy_with_logits(logits[:, :, part], y[:, :, part])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in steps:
            with torch.no_grad():
                v = torch.cat([net(*(q[j] for q in x), mid[j])[:, 1] for j in np.array_split(te, len(te) // 512 + 1)])
                prob = v.softmax(1) if kind == "categorical" else v.sigmoid()
                preds.append(prob[:, [tasks.index(kind)]].numpy() if kind in tasks else prob.numpy())
    if not archive[te].any():
        torch.save(net.state_dict(), file.with_suffix(".pt"))
    assert np.isfinite(preds).all()
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, p=preds, ids=te)
    os.replace(tmp, file)


for block, seeds in enumerate(blocks):
    for mode in ["event", "strict"]:
        folds = (
            [(e, None) for e in events + ["external"]]
            if mode == "event"
            else sorted(set(zip(rows.event[archive], rows["map"][archive])))
        )
        pred = np.full((len(rows), 3, 3, 3), np.nan)
        for i, (ev, mp) in enumerate(folds):
            tr = np.flatnonzero(archive & (rows.event != ev) & (rows["map"] != mp))
            te = (
                np.flatnonzero((rows.event == ev) & (rows["map"] == mp))
                if mp
                else np.flatnonzero(~archive if ev == "external" else rows.event == ev)
            )
            if mp:
                assert not set(rows["map"][tr]) & set(rows["map"][te])
            for kind in kinds:
                prs = []
                for seed in seeds:
                    file = out / f"{mode}_{i}_{kind}_{seed}.npz"
                    if not file.exists():
                        fit(tr, te, kind, seed, file)
                    with np.load(file) as z:
                        np.testing.assert_array_equal(z["ids"], te)
                        prs.append(z["p"])
                a = np.mean(prs, axis=0).transpose(1, 0, 2)
                if kind in tasks:
                    pred[te, 0, :, tasks.index(kind)] = a[:, :, 0]
                else:
                    pred[te, 1 if kind == "multilabel" else 2] = a
            print(time.strftime("%T"), block, mode, i, ev, mp, flush=True)
        select = archive if mode == "strict" else np.ones(len(rows), bool)
        z = pred[select]
        assert np.isfinite(z).all()
        np.testing.assert_allclose(z[:, 2].sum(2), 1, atol=2e-6)
        np.savez_compressed(out / f"{mode}_{block}.npz", p=z, ids=np.flatnonzero(select))
        metrics = []
        sub = rows[select]
        for k, model in enumerate(["independent", "multilabel", "categorical"]):
            for j, s in enumerate(steps):
                err = pd.DataFrame((z[:, k, j] - sub[tasks].values) ** 2, index=sub.index, columns=tasks)
                table = err.groupby([sub.event, sub.series]).mean().groupby(level=0).mean()
                table.loc["archive"] = table.loc[events].mean()
                table["model"] = model
                table["steps"] = s
                metrics.append(table)
        report = pd.concat(metrics)
        report.to_csv(out / f"{mode}_{block}.csv")
        print(report.loc["archive"], flush=True)
print("complete")
