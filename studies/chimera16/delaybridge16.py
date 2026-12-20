"""Nested hidden-player firearm risk vs direct movement and route summaries."""

import numpy as np
import pandas as pd
from delaypool16 import context
from delayrisk16 import data, signature
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantbridge16 import predict


def raw_features(i, j, n, design):
    # Summarize the same raw path and movement inputs without event supervision.
    motion = design["move"]
    path = design["long"][:, motion.shape[1] :].reshape(len(i), 3, 8)
    z = np.c_[motion[:, [0, 1, 3, 6, 9, 10, 11, 14, 15, 16, 17, 20]], motion[:, [21, 23]] / 250, path.max(1)]
    v = np.zeros((n, 2, 5, z.shape[1]))
    v[i, j // 5, j % 5] = z
    return np.c_[v.sum(2).reshape(n, -1) / 5, v.max(2).reshape(n, -1)]


def main(repaired=False):
    tag = "prior" if repaired else ""
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    use = ix[ix < len(dev)]
    f = d.iloc[ix].reset_index(drop=True)
    r, j, _, design = data(d, h, repaired)
    i = ix.searchsorted(r)
    np.testing.assert_array_equal(ix[i], r)
    eligible = np.zeros((len(ix), 10), bool)
    eligible[i, j] = True
    assert (~eligible.any(1)).sum() == 2
    avail, pool = context(d, h, ix, eligible)
    state = np.c_[designs(d, h)[0]["step"][ix], avail]
    direct = np.c_[state, raw_features(i, j, len(ix), design)]
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    sig = signature(design)
    for split in ("teams", "maps"):
        pred = {}
        with np.load(OUT / f"delayrisk{tag}-{split}-local.npz") as cache:
            if repaired:
                assert cache["signature"].item() == sig
            np.testing.assert_array_equal(cache["r"], r[r < len(dev)])
            np.testing.assert_array_equal(cache["j"], j[r < len(dev)])
            check = {key: cache[key][:, 1:] for key in ("move", "long")}
        for num, (_, _, tr, te) in enumerate(folds(d, split == "maps")):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not set(f.series.iloc[a]) & set(f.series.iloc[b])
            train = np.flatnonzero(np.isin(i, a))
            test = np.flatnonzero(np.isin(i, b))
            variants = dict(state=state, direct=direct)
            with np.load(OUT / f"delayinner{tag}-{split}-{num}-local.npz") as inner:
                if repaired:
                    assert inner["signature"].item() == sig
                for key, arr in dict(a=train, b=test, r=r[train], j=j[train]).items():
                    np.testing.assert_array_equal(inner[key], arr)
                for key in ("move", "long"):
                    risk = np.zeros((len(ix), 10, 2))
                    risk[i[train], j[train]] = inner[key]
                    risk[i[test], j[test]] = check[key][test]
                    blocks = pool(risk)
                    variants[key] = np.c_[direct, blocks["actual"]]
                    if key == "long":
                        for group in ("team", "wrong", "early", "late"):
                            variants[group] = np.c_[direct, blocks[group]]
                        variants["compact"] = np.c_[state, blocks["actual"]]
                        risk[:, :, 1] += risk[:, :, 0]
                        risk[:, :, 0] = 0
                        variants["any"] = np.c_[direct, pool(risk)["late"]]
            for key, z in variants.items():
                dst = pred.setdefault(key, np.full(len(use), np.nan))
                assert np.isnan(dst[b]).all()
                dst[b] = predict(z, f.win.to_numpy(), a, b)[:, 1]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"delaybridge{tag}-{split}-local.npz", **pred)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        pairs = [
            ("direct", "state"),
            ("compact", "state"),
            ("move", "direct"),
            ("team", "direct"),
            ("any", "direct"),
            ("late", "direct"),
            ("early", "direct"),
        ]
        for key, ctrl in pairs + [("long", k) for k in ("direct", "move", "team", "wrong", "early", "late", "any")]:
            p, q = pred[key], pred[ctrl]
            gain = np.zeros(len(dev))
            gain[use] = (q - y[use]) ** 2 - (p - y[use]) ** 2
            adj = ref.copy()
            adj[use] = np.clip(ref[use] + 0.5 * (p - q), 0, 1)
            transfer = interval(dev, w, (ref - y) ** 2 - (adj - y) ** 2)
            rows.append(
                dict(
                    split=split,
                    model=key,
                    control=ctrl,
                    **interval(dev, w, gain),
                    **{"transfer_" + k: t for k, t in transfer.items()},
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"delaybridge{tag}.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
