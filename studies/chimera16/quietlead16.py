"""Predict the first injury in ticks 17..64. Keep early hits as negatives."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from mappeek16 import features
from order16 import interval, weights
from quietcalls16 import evaluate
from quietpeek16 import design


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    r, j, v = design(d, h)
    c = (r < len(dev)).sum()
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    y = (t > 16) & (t <= 64)
    allhits = (t > 0) & (t <= 64)
    z = np.load(OUT / "mappast-local.npz")
    raw = features(d, h, z["r"], z["j"], z["x"], mask_missing=False)["recent"]
    ix = np.searchsorted(z["r"] * 10 + z["j"], 10 * r + j)
    original = raw[ix]
    print("changed rows", np.any(original != v["base"], axis=1).sum())
    frame = d.iloc[r[:c]].reset_index(drop=True)
    w = weights(frame)
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {k: np.full(c, np.nan) for k in ("base", "stop", "lag", "original")}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for k in ("base", "stop", "lag"):
                pred[k][b] = fit(v[k], y, a, b)
            pred["original"][b] = fit(original, allhits, a, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        old = np.load(OUT / f"quietpeek-{split}-local.npz")
        pred["masked"] = old["base"]
        pred["short"] = old["stop"]
        np.savez(OUT / f"quietlead-{split}-local.npz", r=r[:c], j=j[:c], **pred)
        for key, ctrl in [("stop", "base"), ("stop", "lag"), ("stop", "short"), ("masked", "original")]:
            target = (allhits if key == "masked" else y)[:c]
            p, q = pred[key], pred[ctrl]
            loss = (target - p) ** 2
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    n=c,
                    events=target.sum(),
                    rate=w @ target,
                    mean=w @ p,
                    brier=w @ loss,
                    **interval(frame, w, (target - q) ** 2 - loss),
                )
            )
        calls.extend(evaluate(dev, r[:c], j[:c], split, {k: pred[k] for k in ("base", "stop", "short")}, minimum=17))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "quietlead.csv", index=False)
    pd.DataFrame(calls).to_csv(OUT / "quietleadcalls.csv", index=False)
    print(out.round(8).to_string(index=False))


if __name__ == "__main__":
    main()
