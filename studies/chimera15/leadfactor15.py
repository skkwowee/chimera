"""Estimate lead direction on unequal training examples and integrate over equality."""

import numpy as np
import pandas as pd
from firstfactor15 import fields_for
from firstweight15 import interval
from pacelead15 import outcomes
from revision15 import windows
from sklearn.ensemble import HistGradientBoostingRegressor
from swing15 import DEST, load_forecasts, partition, weights


def main():
    from features14 import development, make_blocks

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, g = windows(d, h)
    q = g["quiet"]
    seconds = d.seconds.to_numpy()
    first = (
        d.assign(eligible=np.where(q, seconds, np.inf))
        .groupby(["series", "demo", "round"])
        .eligible.transform("min")
        .to_numpy()
    )
    initial = q & (seconds == first)
    x = fields_for(d, h, r, g)
    clock = np.column_stack([seconds, initial, make_blocks(d, h, r)["economy"]])
    features = dict(
        clock=clock,
        stale=np.c_[clock, x["route"][prev]],
        direct=np.c_[clock, x["direct"]],
        current=np.c_[clock, x["route"]],
    )
    ticks = np.load(DEST / "firsttick_local.npy")[:, :10]
    rows = []
    for split in ("teams", "maps"):
        for horizon in (10, 20, 30):
            unequal, y = outcomes(ticks, horizon)
            y = y[: len(d)]
            p = {k: np.full(n, np.nan) for k in features}
            for f in range(8):
                tr, te = partition(d, f)
                for name in [None] if split == "teams" else sorted(d.iloc[te]["map"].unique()):
                    same = d["map"].eq(name).to_numpy()
                    train = tr[q[tr] & ~same[tr] & (unequal[tr] > 0)]
                    test = te[q[te] & (same[te] if name else True)]
                    if not len(test):
                        continue
                    assert (y[train] != 0.5).all() and not same[train].any()
                    for k, z in features.items():
                        model = HistGradientBoostingRegressor(
                            max_iter=45,
                            max_leaf_nodes=5,
                            min_samples_leaf=80,
                            early_stopping=False,
                            l2_regularization=6,
                            random_state=15,
                        )
                        model.fit(z[train], y[train])
                        p[k][test] = model.predict(z[test]).clip(0.005, 0.995)
                print(split, horizon, f, flush=True)
            u = np.load(DEST / f"pacelead-{split}-unequal{horizon}-local.npz")
            straight = np.load(DEST / f"pacelead-{split}-lead{horizon}-local.npz")
            pred = {k: 0.5 + u["current"] * (v - 0.5) for k, v in p.items()}
            pred["straight"] = straight["current"]
            pred["neutral"] = np.full(n, 0.5)
            pred["bothdirect"] = 0.5 + u["direct"] * (p["direct"] - 0.5)
            assert all(np.isfinite(v[q[:n]]).all() for v in pred.values())
            np.savez(DEST / f"leadfactor-{split}-{horizon}-local.npz", **pred)
            for sample, mask in dict(first=initial, window=q).items():
                ix = np.flatnonzero(mask[:n])
                frame = dev.iloc[ix]
                w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
                for k, v in pred.items():
                    if k == "current":
                        continue
                    old = (v[ix] - y[ix]) ** 2
                    new = (pred["current"][ix] - y[ix]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            horizon=horizon,
                            sample=sample,
                            windows=len(ix),
                            control=k,
                            recipe="current",
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    pd.DataFrame(rows).to_csv(DEST / "leadfactor.csv", index=False)


if __name__ == "__main__":
    main()
