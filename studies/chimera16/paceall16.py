"""All living slots on preplant windows. Ridge forecasts of one-second pace changes."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts, windows
from order16 import interval, weights
from pacehear16 import signals
from pacekin16 import controls
from value16 import future


def outcomes(d, h, r, j):
    nxt = future(windows(d, h)[0])[5][r]
    ok = nxt >= 0
    np.testing.assert_array_equal(h[nxt[ok], 6, j[ok], :6], h[r[ok], -1, j[ok], :6])
    ok[ok] = h[nxt[ok], 8, j[ok], 5] > 0

    def speed(a):
        return np.linalg.norm(np.diff(a, axis=1), axis=2).sum(1)

    delta = np.full(len(j), np.nan)
    delta[ok] = speed(h[nxt[ok], 6:9, j[ok], :2]) - speed(h[r[ok], -3:, j[ok], :2])
    return ok, np.c_[delta >= 60, delta <= -60]


def inputs(d, h, r, j, pose_cache="finepose"):
    z = signals(d, h, r, j)
    pose = np.load(OUT / f"{pose_cache}-local.npy", mmap_mode="r")[r, -9:, j, :2]
    np.testing.assert_allclose(pose[:, ::4], h[r, -3:, j, :2], atol=0.01)
    speed = np.linalg.norm(np.diff(pose, axis=1), axis=2) * 8
    z["fine"] = np.c_[speed, speed**2, speed[:, -1, None] >= np.array([15, 70, 120, 160, 210])]
    own = controls(d, h, r, j)
    move = np.linalg.norm(np.diff(h[:, -3:, :, :2], axis=1), axis=3).sum(1)
    live = h[:, -1, :, 5] > 0

    def totals(v):
        return v.reshape(len(d), 2, 5).sum(2)[r]

    context = np.c_[
        totals(live), totals(live * move / 250), totals(live * (move >= 130)), j >= 5, d.seconds.to_numpy()[r] / 100
    ]
    blocks = dict(base=np.c_[own, context], **z)
    x = np.column_stack(list(blocks.values())).astype(float)
    assert np.isfinite(x).all()
    indices = {}
    start = 0
    for key, v in blocks.items():
        indices[key] = np.arange(start, start + v.shape[1])
        start += v.shape[1]
    specs = dict(
        base=[],
        fine=["fine"],
        recent=["fine", "own"],
        prior=["fine", "lag"],
        total8=["fine", "own", "totals"],
        exposure=["fine", "own", "totals", "ally", "enemy"],
        alternate=["fine", "own", "totals", "wrong"],
        own=["own"],
        lag=["lag"],
        peer=["peer"],
        counts=["own", "totals"],
        ally=["own", "totals", "ally"],
        enemy=["own", "totals", "enemy"],
        both=["own", "totals", "ally", "enemy"],
        wrong=["own", "totals", "wrong"],
    )
    return x, {k: np.concatenate([indices["base"]] + [indices[i] for i in l]) for k, l in specs.items()}


def main(pose_cache="finepose", report="paceall"):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    i, j = np.where(h[ix, -1, :, 5] > 0)
    r = ix[i]
    ok, y = outcomes(d, h, r, j)
    x, specs = inputs(d, h, r, j, pose_cache)
    scored = r < n
    count = scored.sum()
    print(x.shape, count, ok[scored].sum(), flush=True)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, j, 0] > 0
    assert not inv[j >= 5].any()
    assert (inv & scored & ok).sum() == 5637
    rows = []
    for split in ("teams", "maps"):
        pred = {k: np.full((count, 2), np.nan) for k in specs}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr) & ok)
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            center = x[a].mean(0)
            scale = x[a].std(0).clip(min=0.01)
            u = (x[a] - center) / scale
            v = (x[b] - center) / scale
            avg = y[a].mean(0)
            gram = u.T @ u + 100 * np.eye(x.shape[1])
            rhs = u.T @ (y[a] - avg)
            for key, k in specs.items():
                assert np.isnan(pred[key][b]).all()
                beta = np.linalg.solve(gram[np.ix_(k, k)], rhs[k])
                pred[key][b] = np.clip(avg + v[:, k] @ beta, 0, 1)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"{report}-{split}-local.npz", r=r[scored], j=j[scored], **pred)
        for group, g in dict(all=j >= 0, carrier=inv, other_t=(j < 5) & ~inv, ct=j >= 5).items():
            take = np.flatnonzero(g & scored & ok)
            f = d.iloc[r[take]].reset_index(drop=True)
            w = weights(f)
            for t, target in enumerate(("surge", "brake")):
                truth = y[take, t]
                for key, ctrl in [
                    ("own", "base"),
                    ("fine", "base"),
                    ("recent", "fine"),
                    ("recent", "prior"),
                    ("total8", "recent"),
                    ("exposure", "total8"),
                    ("exposure", "alternate"),
                    ("own", "peer"),
                    ("own", "lag"),
                    ("counts", "own"),
                    ("ally", "counts"),
                    ("enemy", "counts"),
                    ("both", "counts"),
                    ("both", "wrong"),
                ]:
                    p = pred[key][take, t]
                    q = pred[ctrl][take, t]
                    loss = (truth - p) ** 2
                    rows.append(
                        dict(
                            split=split,
                            group=group,
                            target=target,
                            model=key,
                            control=ctrl,
                            eligible=(g & scored).sum(),
                            observed=len(take),
                            events=truth.sum(),
                            rate=w @ truth,
                            mean=w @ p,
                            brier=w @ loss,
                            **interval(f, w, (truth - q) ** 2 - loss),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f"{report}.csv", index=False)
    print(out.query("group=='all' or (model=='own' and control=='base')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
