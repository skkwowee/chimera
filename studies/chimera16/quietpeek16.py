"""Refit firearm injury risk before own firing or damage. No opponent positions."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from mappeek16 import features
from order16 import interval, weights
from peekstop16 import features as stopping


def design(d, h):
    z = np.load(OUT / "mappast-local.npz")
    r, j, x = z["r"], z["j"], z["x"]
    aim = np.load(OUT / "peekaim-local.npz")
    np.testing.assert_array_equal([r, j], [aim["r"], aim["j"]])
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:, j]
    quiet = ~fire.any(1) & (h[r, -3, j, 5] == h[r, -1, j, 5])
    base = features(d, h, r, j, x)["recent"][quiet]
    a, b, c = np.split(aim["x"][quiet], 3, axis=1)
    r, j = r[quiet], j[quiet]
    s = stopping(r, j)
    stop = np.c_[base, s["stop"]]
    return (
        r,
        j,
        dict(
            base=base,
            stop=stop,
            lag=np.c_[base, s["lag"]],
            aim=np.c_[stop, a],
            past=np.c_[stop, b],
            wrong=np.c_[stop, c],
            open=np.c_[stop, a[:, 4:]],
            static=np.c_[stop, a[:, :4]],
        ),
    )


def main():
    d, h, _, _ = development()
    r, j, variants = design(d, h)
    n = len(load_forecasts()[0])
    count = (r < n).sum()
    assert count == 92460 and (r[:count] < n).all()
    t = np.load(OUT / "delayreply-local.npy", mmap_mode="r")[r, j, 0]
    y = (t > 0) & (t <= 64)
    frame = d.iloc[r[:count]].reset_index(drop=True)
    rows = []
    for split in ("teams", "maps"):
        pred = {key: np.full(count, np.nan) for key in variants}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for key, v in variants.items():
                pred[key][b] = fit(v, y, a, b)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"quietpeek-{split}-local.npz", r=r[:count], j=j[:count], **pred)
        old = np.load(OUT / f"mappeek-{split}-local.npz")
        ix = np.searchsorted(old["r"] * 10 + old["j"], r[:count] * 10 + j[:count])
        np.testing.assert_array_equal(old["j"][ix], j[:count])
        pred["pooled"] = old["recent"][ix]
        for scope, keep in dict(all=np.ones(count, bool), delayed=(t[:count] == 0) | (t[:count] > 16)).items():
            ix = np.flatnonzero(keep)
            dev = frame.iloc[ix].reset_index(drop=True)
            w = weights(dev)
            for key, ctrl in [
                ("base", "pooled"),
                ("stop", "base"),
                ("stop", "lag"),
                ("aim", "stop"),
                ("aim", "base"),
                ("aim", "wrong"),
                ("aim", "past"),
                ("aim", "static"),
                ("open", "stop"),
            ]:
                p, q = pred[key][ix], pred[ctrl][ix]
                target = y[ix]
                loss = (target - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        n=len(ix),
                        events=target.sum(),
                        rate=w @ target,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(dev, w, (target - q) ** 2 - loss),
                    )
                )
        print(split, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "quietpeek.csv", index=False)
    print(out.query("scope=='all'").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
