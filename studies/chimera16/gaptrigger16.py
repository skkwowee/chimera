"""Rank next shooters on the existing 30% warning policy.
Train on unique next shots through 3 s including misses, evaluate on all
warnings. Conditional scores are ranks only. Reverse movement and swap
teammates' recent activity before fitting the controls.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit


def main():
    d, h, _, _ = development()
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    alive = h[:, -1, :, 5] > 0
    r = np.flatnonzero((alive.reshape(-1, 2, 5).sum(2) >= 2).all(1) & ~fire[:, -1].any(1))
    assert (r < len(load_forecasts()[0])).sum() == 8854
    shot = np.load(OUT / "nextfire-local.npy")[r]
    shot = np.where(shot > 0, shot, 193)
    first = shot.min(1)
    unique = (first <= 192) & ((shot == first[:, None]).sum(1) == 1)
    actor = shot.argmin(1)
    live = alive[r]
    assert live[unique, actor[unique]].all()
    x = h[r, -1]
    e, i = np.where(live)
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    aim = np.exp(-degrees(x) / 15)
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 800)
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"][r, -1]
    smoke = view["smoke"][r, -1]
    rays = np.load(OUT / "projectray-local.npy", mmap_mode="r")[r]

    def pool(*values):
        return np.column_stack([(v[e, i] * valid[e, i]).max(1) for v in values])

    base = np.c_[
        i >= 5,
        x[e, i, 5],
        x[e, i, 7],
        pool(near, aim, aim * near, seen, seen * aim, seen.transpose(0, 2, 1), smoke * aim),
    ]
    speed = np.linalg.norm(x[:, :, :2] - h[r, -2, :, :2], axis=2)
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, 1, 0]

    def history(j):
        return np.c_[speed[e, j], np.log1p(fire[r[e], :-1, j]), np.log1p(steps[e, :, j])]

    # Rotate over the living players of each side, skipping dead slots.
    peer = i.copy()
    for k in range(1, 5):
        v = (i + k) % 5 + i // 5 * 5
        take = (peer == i) & live[e, v]
        peer[take] = v[take]
    assert (peer != i).all()

    def project(k):
        return pool(*[rays[:, :, :, k, t] * v for t in (0, 1) for v in (1, aim, near)])

    hist = history(i)
    rival = (near[e, i] * aim[e, i] * valid[e, i]).argmax(1)
    assert valid[e, i, rival].all()

    def focus(j):
        return np.c_[
            near[e, i, j],
            aim[e, i, j],
            aim[e, j, i],
            x[e, j, 5],
            x[e, j, 7],
            speed[e, j],
            speed[e, j] >= 80,
            speed[e, i] >= 80,
            seen[e, j, i],
            steps[e, -1, j],
        ]

    other = rival.copy()
    for k in range(1, 5):
        v = (rival + k) % 5 + rival // 5 * 5
        take = (other == rival) & live[e, v]
        other[take] = v[take]
    assert (rival != other).all()
    models = dict(
        state=base,
        focus=np.c_[base, hist, focus(rival)],
        wrong=np.c_[base, hist, focus(other)],
        move=np.c_[base, hist[:, 0]],
        activity=np.c_[base, hist],
        peer=np.c_[base, history(peer)],
        forward=np.c_[base, hist, project(0)],
        reverse=np.c_[base, hist, project(1)],
    )
    y = actor[e] == i
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapname-{split}-local.npz")
        calls = np.searchsorted(r, z["r"])
        np.testing.assert_array_equal(r[calls], z["r"])
        need = np.isin(e, calls)
        preds = {k: np.full(len(e), np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            a = (np.isin(r, tr) & unique)[e]
            b = np.isin(r, te)[e] & need
            if not b.any():
                continue
            assert not set(d.series.iloc[r[e[a]]]) & set(d.series.iloc[r[e[b]]])
            for key, f in models.items():
                assert np.isnan(preds[key][b]).all()
                preds[key][b] = fit(f, y, a, b)
        preds["aligned"] = pool(near * aim).ravel()
        choice = {"pair": z["state"][:, 0]}
        for key, p in preds.items():
            assert np.isfinite(p[need]).all()
            scores = np.full(live.shape, -np.inf)
            scores[e[need], i[need]] = p[need]
            choice[key] = scores[calls].argmax(1)
        np.savez(OUT / f"gaptrigger-{split}-local.npz", r=r[calls], **choice)
        u = unique[calls]
        t = first[calls]
        group = pd.factorize(d.series.iloc[r[calls]])[0]
        n = group.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for key, pick in choice.items():
            correct = (pick == actor[calls]) & u
            for ref in ("state", "pair"):
                diff = correct.astype(int) - ((choice[ref] == actor[calls]) & u)
                boot = w @ np.bincount(group, diff) / (w @ np.bincount(group))
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        ref=ref,
                        calls=len(calls),
                        unique=u.sum(),
                        correct=correct.sum(),
                        precision=correct.mean(),
                        lead_s=np.median(t[correct]) / 64,
                        timely=(correct & (t >= 32)).sum(),
                        attributable=(correct & z["target"]).sum(),
                        gain=diff.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaptrigger.csv", index=False)
    print(df.query("ref=='state'").to_string(index=False))


if __name__ == "__main__":
    main()
