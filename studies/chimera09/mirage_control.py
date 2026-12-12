"""Fit all 22 Mirage demos, excluding the scored event, with 09 update budgets."""

import fcntl
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from report import blocks, events, root, rows, score
from temporal import Predictor, transform

dest = root / "mirage_control"
dest.mkdir(exist_ok=True)
lock = (dest / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
p = Path("outputs/chimera08")
d = pd.read_csv(p / "archive.csv")
h = np.concatenate(
    [np.load(q) for q in [p / "archive.npy", Path("outputs/chimera07/history.npy"), p / "history.npy"]]
).astype(np.float32)
h[..., :2] /= 1000
x = transform(h, rows[["freeze_end", "tick", "side"]].values)
y = torch.tensor(d.expanded.values, dtype=torch.float32)
steps = [240, 480, 960]
cols = [f"mirage_{s}" for s in steps]
for block, seeds in enumerate(blocks):
    results = []
    for i, event in enumerate(events + ["external"]):
        sel = (d["map"] == "de_mirage") & (d.event != event)
        tr = np.flatnonzero(sel)
        test = np.flatnonzero(d.event == event) if i < 10 else np.arange(len(d), len(rows))
        assert not set(rows.series.iloc[tr]) & set(rows.series.iloc[test])
        w = 1 / d[sel].groupby("series").series.transform("size").to_numpy()
        predictions = []
        for seed in seeds:
            file = dest / f"{i}_{seed}.npy"
            if not file.exists():
                torch.manual_seed(seed)
                net = Predictor()
                opt = torch.optim.AdamW(net.parameters(), lr=0.003)
                rng = np.random.default_rng(seed)
                preds = []
                for step, idx in enumerate(rng.choice(tr, (960, 192), p=w / w.sum()), 1):
                    if step % 80 == 0 and time.time() >= int(os.environ.get("CHIMERA_DEADLINE", "1797093960")):
                        raise SystemExit("cutoff")
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(net(*(q[idx] for q in x)), y[idx])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if step in steps:
                        with torch.no_grad():
                            preds.append(
                                torch.cat(
                                    [
                                        net(*(q[ids] for q in x)).sigmoid()
                                        for ids in np.array_split(test, 1 + len(test) // 512)
                                    ]
                                ).numpy()
                            )
                temp = file.with_suffix(".tmp.npy")
                np.save(temp, np.stack(preds))
                os.replace(temp, file)
            predictions.append(np.load(file))
        r = rows.iloc[test].copy()
        r[cols] = np.mean(predictions, axis=0).T
        results.append(r)
        print("Finished", block, event, flush=True)
    f = pd.concat(results).sort_index()
    if block == 0:
        np.testing.assert_allclose(f.mirage_240.iloc[: len(d)], pd.read_csv(p / "crossfit.csv").mirage, atol=2e-6)
    f.to_csv(dest / f"prediction_{block}.csv.gz", index=False)
    table = score(f, cols)
    table.loc["archive"] = table.loc[events].mean()
    table.to_csv(dest / f"score_{block}.csv")
    print(table.tail(), flush=True)
