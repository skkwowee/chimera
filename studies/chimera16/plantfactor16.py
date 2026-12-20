"""Separate competing event weights from round winner weights within outer folds."""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantcall16 import features
from plantcompete16 import labels
from plantvision16 import cues
from plantweight16 import fit, schemes


def contrasts():
    yield "base_r", "base_w"
    yield "direct_r", "direct_w"
    for name, ctrl in [("compact", "base"), ("full", "direct")]:
        for winner in "wr":
            for event in "wr":
                yield f"{name}_{event}{winner}", f"{ctrl}_{winner}"
            yield f"{name}_r{winner}", f"{name}_w{winner}"
        for event in "wr":
            yield f"{name}_{event}r", f"{name}_{event}w"
        yield name + "_rr", name + "_ww"


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    ix, _, xs = features(d, h)
    f = d.iloc[ix].reset_index(drop=True)
    m = ix < n
    use = ix[m]
    sub = f[m].reset_index(drop=True)
    y = dev.win.to_numpy()
    win = f.win.to_numpy()
    np.testing.assert_array_equal(y[use], win[m])
    lab = labels(d, ix)
    x = np.c_[xs["full"], cues(d, h, ix)["team"]]
    base = designs(d, h)[0]["step"][ix]
    direct = np.c_[base, x]
    rows = []
    w = weights(dev)
    v = weights(sub)
    modes = ["window", "round"]
    for split in ("teams", "maps"):
        check = np.load(OUT / f"plantweight-{split}-local.npz")
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            g = pd.factorize(f.series.iloc[a], sort=True)[0] % 3
            scores = {k: np.full((len(ix), 2), np.nan) for k in modes}
            for train, test in [(a[g != k], a[g == k]) for k in range(3)] + [(a, b)]:
                assert not set(f.series.iloc[train]) & set(f.series.iloc[test])
                sw = schemes(f.iloc[train])
                for key, p in scores.items():
                    p[test] = fit(x, lab, train, test, sw[key])[:, 1:]
            variants = dict(base=base, direct=direct)
            for key, p in scores.items():
                np.testing.assert_allclose(p[b], check[key][b, 1:], atol=1e-8)
                variants["compact_" + key[0]] = np.c_[base, p]
                variants["full_" + key[0]] = np.c_[direct, p]
            outer = schemes(f.iloc[a])
            for key, z in variants.items():
                for mode in modes:
                    k = key + ("_" if "_" not in key else "") + mode[0]
                    dst = pred.setdefault(k, np.full(len(sub), np.nan))
                    assert np.isnan(dst[b]).all()
                    dst[b] = fit(z, win, a, b, outer[mode])[:, 1]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.testing.assert_allclose(
            pred["base_w"], np.load(OUT / f"plantcompete-{split}-local.npz")["win_base"][:, 0], atol=1e-8
        )
        np.savez(OUT / f"plantfactor-{split}-local.npz", **pred)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        for key, ctrl in contrasts():
            p, q = pred[key], pred[ctrl]
            diff = np.zeros(n)
            diff[use] = p - q
            gain = np.zeros(n)
            gain[use] = (q - y[use]) ** 2 - (p - y[use]) ** 2
            adj = np.clip(ref + 0.5 * diff, 0, 1)
            transfer = interval(dev, w, (ref - y) ** 2 - (adj - y) ** 2)
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    eligible_brier=v @ (p - y[use]) ** 2,
                    eligible_gain=v @ gain[use],
                    window_gain=gain[use].mean(),
                    **interval(dev, w, gain),
                    **{"transfer_" + k: t for k, t in transfer.items()},
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantfactor.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
