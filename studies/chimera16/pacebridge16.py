"""Nested per-player forecasts of pace changes as preplant winner inputs."""

import numpy as np
import pandas as pd
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from paceall16 import inputs, outcomes
from pacepool16 import context
from plantbridge16 import predict


def nested(f, i, j, x, specs, ok, y, a, b, check):
    g = pd.factorize(f.series.iloc[a], sort=True)[0] % 3
    scores = {key: np.zeros((len(f), 10, 2)) for key in ("base", "fine", "total8", "exposure")}
    seen = np.zeros(len(i), bool)
    for train, test in [(a[g != k], a[g == k]) for k in range(3)] + [(a, b)]:
        assert not set(f.series.iloc[train]) & set(f.series.iloc[test])
        tr = np.flatnonzero(np.isin(i, train) & ok)
        te = np.flatnonzero(np.isin(i, test))
        assert not seen[te].any()
        seen[te] = True
        mean = x[tr].mean(0)
        sd = x[tr].std(0).clip(min=0.01)
        u = (x[tr] - mean) / sd
        v = (x[te] - mean) / sd
        avg = y[tr].mean(0)
        gram = u.T @ u + 100 * np.eye(x.shape[1])
        rhs = u.T @ (y[tr] - avg)
        for key, p in scores.items():
            k = specs[key]
            beta = np.linalg.solve(gram[np.ix_(k, k)], rhs[k])
            vals = np.clip(avg + v[:, k] @ beta, 0, 1)
            if test is b:
                np.testing.assert_allclose(vals, check[key][te], atol=1e-8)
            p[i[te], j[te]] = vals
    np.testing.assert_array_equal(seen, np.isin(i, np.r_[a, b]))
    return scores


def main(repaired=False):
    source = "paceprior" if repaired else "paceall"
    report = "pacebridgeprior" if repaired else "pacebridge"
    pose_cache = "poseprior" if repaired else "finepose"
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    ok, y = outcomes(d, h, r, j)
    x, specs = inputs(d, h, r, j, pose_cache)
    f = d.iloc[ix].reset_index(drop=True)
    use = ix[ix < len(dev)]
    base = designs(d, h)[0]["step"][ix]
    pool = context(d, h, ix)
    pose = np.load(OUT / f"{pose_cache}-local.npy", mmap_mode="r")[r, -9:, j, :2]
    speed = np.linalg.norm(np.diff(pose, axis=1), axis=2) * 8 / 250
    raw = np.zeros((len(ix), 10, 2))
    raw[i, j] = np.c_[speed[:, -1], speed.mean(1)].clip(0, 1)
    direct = np.c_[base, pool(raw)["actual"]]
    w = weights(dev)
    win = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"{source}-{split}-local.npz") as cache:
            check = {key: cache[key] for key in ("base", "fine", "total8", "exposure")}
            np.testing.assert_array_equal(cache["r"], r[r < len(dev)])
            np.testing.assert_array_equal(cache["j"], j[r < len(dev)])
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            scores = nested(f, i, j, x, specs, ok, y, a, b, check)
            variants = dict(base=base, direct=direct)
            for key, p in scores.items():
                blocks = pool(p)
                variants["coarse" if key == "base" else key] = np.c_[direct, blocks["actual"]]
                if key == "total8":
                    variants["compact"] = np.c_[base, blocks["actual"]]
                    variants["team"] = np.c_[direct, blocks["team"]]
                    variants["wrong"] = np.c_[direct, blocks["wrong"]]
            for name, z in variants.items():
                dst = pred.setdefault(name, np.full(len(use), np.nan))
                assert np.isnan(dst[b]).all()
                dst[b] = predict(z, f.win.to_numpy(), a, b)[:, 1]
        assert all(np.isfinite(p).all() for p in pred.values())
        np.testing.assert_allclose(pred["base"], np.load(OUT / f"plantfactor-{split}-local.npz")["base_w"])
        np.savez(OUT / f"{report}-{split}-local.npz", **pred)
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        for key, ctrl in [
            ("direct", "base"),
            ("compact", "base"),
            ("team", "direct"),
            ("total8", "direct"),
            ("total8", "team"),
            ("total8", "wrong"),
            ("fine", "direct"),
            ("fine", "coarse"),
            ("total8", "fine"),
            ("exposure", "total8"),
        ]:
            p, q = pred[key], pred[ctrl]
            gain = np.zeros(len(dev))
            gain[use] = (q - win[use]) ** 2 - (p - win[use]) ** 2
            adj = ref.copy()
            adj[use] = np.clip(ref[use] + 0.5 * (p - q), 0, 1)
            transfer = interval(dev, w, (ref - win) ** 2 - (adj - win) ** 2)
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
    out.to_csv(OUT / f"{report}.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
