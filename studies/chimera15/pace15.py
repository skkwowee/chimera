"""Prospective quiet-window models with matched clock, stale and current scene controls."""

import numpy as np
import pandas as pd
from firstcomplete15 import tick_labels
from firstfactor15 import fields_for
from firstweight15 import interval
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, weights


def main(targets=None, prefix="pace"):
    from features14 import development, make_blocks

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, g = windows(d, h)
    q = g["quiet"]
    assert (prev[q] >= 0).all()
    keys = ["series", "demo", "round"]
    seconds = d.seconds.to_numpy()
    first = d.assign(eligible=np.where(q, seconds, np.inf)).groupby(keys).eligible.transform("min").to_numpy()
    inputs = fields_for(d, h, r, g)
    base = make_blocks(d, h, r)
    clock = np.column_stack([seconds, (seconds == first), base["economy"]])
    x = inputs["route"]
    fields = dict(
        clock=clock,
        stale=np.c_[clock, x[prev]],
        direct=np.c_[clock, inputs["direct"]],
        current=np.c_[clock, x],
        change=np.c_[clock, x, x - x[prev]],
    )
    t = tick_labels(h)[0]
    assert np.allclose(t[q].sum(1), 1)
    tasks = targets(h, q) if targets else [("event", (t[:, 10] == 0).astype(float)), ("win", d.win.to_numpy())]
    rows = []
    for split in ("teams", "maps"):
        for task, y in tasks:
            pred = {k: np.full(n, np.nan) for k in fields}
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[q[tr] & ~same[tr]]
                    test = te[q[te] & (same[te] if name else True)]
                    if not len(test):
                        continue
                    assert not name or not same[train].any()
                    for key, z in fields.items():
                        model = HistGradientBoostingRegressor(
                            max_iter=45,
                            max_leaf_nodes=5,
                            min_samples_leaf=80,
                            early_stopping=False,
                            l2_regularization=6,
                            random_state=15,
                        )
                        model.fit(z[train], y[train])
                        pred[key][test] = model.predict(z[test]).clip(0.005, 0.995)
                print(split, task, f, flush=True)
            assert all(np.isfinite(p[q[:n]]).all() for p in pred.values())
            np.savez(DEST / f"{prefix}-{split}-{task}-local.npz", **pred)
            for sample, mask in dict(
                first=q & (seconds == first), window=q, **{str(i): q & (seconds == i) for i in range(15, 61, 5)}
            ).items():
                ix = np.flatnonzero(mask[:n])
                frame = dev.iloc[ix]
                w = weights(frame) if sample != "window" else np.full(len(ix), 1 / len(ix))
                for a, b in [("clock", "current"), ("direct", "current"), ("stale", "current"), ("current", "change")]:
                    old = (pred[a][ix] - y[ix]) ** 2
                    new = (pred[b][ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            sample=sample,
                            windows=len(ix),
                            control=a,
                            recipe=b,
                            observed=w @ y[ix],
                            predicted=w @ pred[b][ix],
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(DEST / f"{prefix}.csv", index=False)


if __name__ == "__main__":
    main()
