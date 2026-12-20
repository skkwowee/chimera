"""Nested readiness scores and victim-side win refits at sampled injuries."""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactgroup16 import features
from impacthelper16 import candidates
from impactoccur16 import fit
from order16 import interval, weights


def state(d, h, r, j):
    ev = np.load(OUT / "retaliate-local.npz")["event"][r, j]
    age, src, prev, left, head, _ = ev.T
    row = np.arange(len(r))
    t = 15 - age // 32
    x = h[r, t]
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")[r, 15 - age // 8]
    hp = pose[:, :, 5].copy()
    hp[row, j] = left
    live = hp > 0
    side = j // 5

    def pair(z):
        v = z.reshape(len(r), 2, 5).sum(2)
        return np.c_[v[row, side], v[row, 1 - side]]

    time = d.seconds.to_numpy()[r] - age / 64
    post = x[:, 0, 13]
    return np.c_[
        pair(live),
        pair(hp),
        pair(x[:, :, 7] * live),
        pair(x[:, :, 6] * live),
        side,
        time,
        time**2,
        post,
        post * side,
        time * side,
        time * post,
        prev,
        left,
        left == 0,
        head,
        hp[row, src],
        np.linalg.norm(pose[row, j, :3] - pose[row, src, :3], axis=1),
    ]


def main():
    d, h, _, _ = development()
    r, j, idx, k, x, hit, lag, prior = candidates(d, h)
    n = len(load_forecasts()[0])
    take = r < n
    f = d.iloc[r[take]].reset_index(drop=True)
    age = np.load(OUT / "retaliate-local.npz")["event"][r, j, 0]
    first = np.zeros(len(r), dtype=bool)
    order = np.lexsort((j, -age.astype(int), r))
    first[order[np.r_[True, np.diff(r[order]) != 0]]] = True
    assert first.sum() == len(np.unique(r))
    y = d.win.to_numpy()[r] == (j < 5)
    base = state(d, h, r, j)
    z = features(d, h, r, j, idx, k)
    direct = np.c_[base, z["team"]]
    ans = np.load(OUT / "retaliate-local.npz")["answer"][r, j]
    ally = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    active = (ally & (ans[..., 3:5].any(2) | ans[..., 6:].any(2))).any(1)
    rows = []
    for split in ("teams", "maps", "teams_first", "maps_first"):
        mode = split.split("_")[0]
        check = np.load(OUT / f"impactoccur-{mode}-local.npz")
        eligible = first if split.endswith("_first") else np.ones_like(first)
        pred = {}
        for _, _, tr, te in folds(d, mode == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            groups = pd.factorize(d.series.iloc[r[a]], sort=True)[0] % 3
            scores = {key: np.zeros(len(r)) for key in ("full", "coarse", "prior")}
            for train, test in [(a[groups != g], a[groups == g]) for g in range(3)] + [(a, b)]:
                assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[test]])
                u = np.flatnonzero(np.isin(idx, train))
                v = np.flatnonzero(np.isin(idx, test))
                if not len(v):
                    continue
                for key, s in scores.items():
                    np.maximum.at(s, idx[v], fit(x[key], hit, u, v))
            top = scores["full"]
            np.testing.assert_allclose(top[b], check["top"][b])
            variants = dict(
                state=base,
                direct=direct,
                compact=np.c_[base, top],
                quiet=np.c_[direct, active, top, top * active],
                flag=np.c_[direct, active],
            )
            for key, p in scores.items():
                variants[key] = np.c_[direct, p]
            for key, v in variants.items():
                dst = pred.setdefault(key, np.full(len(f), np.nan))
                assert np.isnan(dst[b]).all()
                dst[b] = fit(v, y, a[eligible[a]], b, 0.1)
        assert all(np.isfinite(p).all() for p in pred.values())
        np.savez(OUT / f"impactvalue-{split}-local.npz", **pred)
        for scope, mask in dict(all=take, quiet=take & ~active, active=take & active).items():
            ix = np.flatnonzero(mask & eligible)
            frame = f.iloc[ix].reset_index(drop=True)
            w = weights(frame)
            for key, ctrl in [
                ("direct", "state"),
                ("compact", "state"),
                ("full", "direct"),
                ("full", "prior"),
                ("full", "coarse"),
                ("quiet", "flag"),
            ]:
                p, q = pred[key][ix], pred[ctrl][ix]
                loss = (y[ix] - p) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        n=len(ix),
                        rate=w @ y[ix],
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(frame, w, (y[ix] - q) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "impactvalue.csv", index=False)
    print(out.query("scope=='all' and model=='compact'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
