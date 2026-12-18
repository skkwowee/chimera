"""Decompose the pair adjustment into side, player margins and interaction."""

import numpy as np
import pandas as pd
from firstrike16 import I, J
from gunaudit16 import rescale
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, weights


def match(q, seed):
    rows = q.sum(3, keepdims=True)
    cols = q.sum(2, keepdims=True)
    z = np.where((rows > 0) & (cols > 0), seed + 1e-10, 0)
    ix = np.arange(len(q))
    for _ in range(2000):
        t = z[ix]
        for _ in range(20):
            t *= rows[ix] / t.sum(3, keepdims=True).clip(min=1e-100)
            t *= cols[ix] / t.sum(2, keepdims=True).clip(min=1e-100)
        z[ix] = t
        ix = ix[np.max(abs(t.sum(3, keepdims=True) - rows[ix]), axis=(1, 2, 3)) > 1e-10]
        if not len(ix):
            break
    for axis in (2, 3):
        np.testing.assert_allclose(z.sum(axis), q.sum(axis), atol=1e-9, rtol=0)
    return z


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid)
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        old = np.load(OUT / f"firepool-{split}-local.npz")["joint"][:, :50].astype(float)
        v = values(d, h, valid, full, split, n)
        q = np.load(OUT / f"gunrace-{split}-local.npz")["split"][:, :100].reshape(n, 50, 2)
        value = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2)
        seed = old.reshape(n, 2, 5, 5)
        sources = dict(np.load(OUT / f"preaim-{split}-local.npz"))
        sources["hidden"] = np.load(OUT / f"gunpool-{split}-local.npz")["hidden"]
        for recipe in ("hidden", "precision", "current", "prior"):
            new = rescale(sources[recipe][:, :50].astype(float), old).reshape(seed.shape)
            side = seed * new.sum((2, 3), keepdims=True) / seed.sum((2, 3), keepdims=True).clip(min=1e-30)
            np.testing.assert_allclose(side.sum((2, 3)), new.sum((2, 3)), atol=1e-10)
            marginal = match(new, seed)
            ref = pred
            for name, p in (("side", side), ("players", marginal), ("joint", new)):
                a = np.clip(pred + ((p.reshape(n, 50) - old) * value).sum(1), 0, 1)
                delta = (ref - y) ** 2 - (a - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        recipe=recipe,
                        step=name,
                        reference=w @ ((ref - y) ** 2),
                        brier=w @ ((a - y) ** 2),
                        mean_shift=w @ abs(a - ref),
                        **interval(dev, w, delta),
                    )
                )
                ref = a
    table = pd.DataFrame(rows)
    print(table[table.split == "maps"].to_string(index=False))
    table.to_csv(OUT / "aimparts.csv", index=False)


if __name__ == "__main__":
    main()
