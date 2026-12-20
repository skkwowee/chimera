"""Test whether opening lag1 is redundant with friendly movement and packing.
Within each side use living players at the current cutoff only. Pair spacing
is straight XYZ, including through walls and floors. Cluster = connected
component at fixed distance. Headings use previous half-second XY motion,
not view angles. No execute or tactical intent labels. Expanded first quiet
development refits and fixed-prediction paired series bootstrap as gaprefit16.
"""

import numpy as np
import pandas as pd
from gaprefit16 import OUT, LogisticRegression, StandardScaler, design, development, folds


def formation(h, r):
    x = h[r, -1, :, :3].reshape(-1, 2, 5, 3).astype(float)
    live = (h[r, -1, :, 5] > 0).reshape(-1, 2, 5)
    n = live.sum(2)
    valid = live[:, :, :, None] & live[:, :, None, :] & ~np.eye(5, dtype=bool)
    delta = x[:, :, :, None] - x[:, :, None, :]
    dist = np.linalg.norm(delta, axis=-1)

    def mean(a):
        return (a * valid).sum((2, 3)) / valid.sum((2, 3))

    pack = [
        mean(dist),
        np.where(valid, dist, 0).max((2, 3)),
        mean(abs(delta[..., 2])),
        np.where(live, np.where(valid, dist, np.inf).min(3), 0).sum(2) / n,
    ]
    for radius in [250, 500]:
        link = valid & (dist <= radius)
        reach = link | (live[:, :, :, None] & np.eye(5, dtype=bool))
        for _ in range(2):
            reach = reach @ reach
        size = reach.sum(3)
        pack.extend([mean(link), size.max(2) / n, (size == 1).sum(2) / n])
    old = h[r, -2, :, :3].reshape(-1, 2, 5, 3)
    move = (x - old)[..., :2]
    length = np.linalg.norm(move, axis=-1)
    moving = (length >= 10) & live
    heading = move / length[..., None].clip(min=1) * moving[..., None]
    align = (heading[:, :, :, None] * heading[:, :, None, :]).sum(-1)
    prior = np.linalg.norm(old[:, :, :, None] - old[:, :, None, :], axis=-1)
    motion = [
        moving.sum(2) / n,
        (length * live).sum(2) / n,
        np.linalg.norm(heading.sum(2), axis=-1) / n,
        mean(align),
        mean((align > 0.8) & (dist < 500)),
        mean(dist - prior),
    ]
    return np.stack(pack, axis=2), np.stack(motion, axis=2)


def main():
    d, n, r, _, age, state, bank = design()
    first = age == 0
    r = r[first]
    use = r < n
    y = d.win.to_numpy()[r]
    base = state[first]
    lag = bank["lag1"][first]
    pack, move = formation(development()[1], r)
    both = np.concatenate([pack, move], axis=2)
    xs = dict(
        state=base,
        packing=np.c_[base, pack.reshape(len(r), -1)],
        movement=np.c_[base, move.reshape(len(r), -1)],
        T=np.c_[base, both[:, 0]],
        CT=np.c_[base, both[:, 1]],
        both=np.c_[base, both.reshape(len(r), -1)],
    )
    group = pd.factorize(d.series.to_numpy()[r[use]])[0]
    w = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
    mass = w @ np.bincount(group)

    def interval(diff):
        lo, hi = np.quantile((w @ np.bincount(group, diff)) / mass, [0.025, 0.975])
        return diff.mean(), lo, hi

    rows = []
    for split in ["teams", "maps"]:
        check = np.load(OUT / f"gaprefit-{split}-first-expanded-local.npz")
        np.testing.assert_array_equal(check["r"], r[use])
        cache = list(folds(d, split == "maps"))
        for name, x in xs.items():
            pred = np.full((len(r), 2), np.nan)
            beta = np.full(len(r), np.nan)
            geom = np.full(len(r), np.nan)
            for _, _, tr, te in cache:
                a, b = np.isin(r, tr), np.isin(r, te)
                if not b.any():
                    continue
                assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
                for j, v in enumerate([x, np.c_[x, lag]]):
                    sc = StandardScaler().fit(v[a])
                    fit = LogisticRegression(C=0.03, max_iter=500).fit(sc.transform(v[a]), y[a])
                    assert fit.n_iter_.max() < 500 and np.isnan(pred[b, j]).all()
                    pred[b, j] = fit.predict_proba(sc.transform(v[b]))[:, 1]
                    if j:
                        beta[b] = fit.coef_[0, -1]
                    else:
                        tr_x = sc.transform(v[a])
                        coef = np.linalg.solve(
                            tr_x.T @ tr_x + 33 * np.eye(v.shape[1]), tr_x.T @ (lag[a] - lag[a].mean())
                        )
                        geom[b] = lag[a].mean() + sc.transform(v[b]) @ coef
            if name == "state":
                np.testing.assert_allclose(pred[use], np.c_[check["state"], check["lag1"]], atol=1e-7)
            a, b = ((pred[use] - y[use, None]) ** 2).T
            old = (check["state"] - y[use]) ** 2
            prev = (check["lag1"] - y[use]) ** 2
            delta, lo, hi = interval(a - b)
            control, cl, ch = interval(old - a)
            joint, jl, jh = interval(prev - b)
            rows.append(
                dict(
                    split=split,
                    control=name,
                    n=use.sum(),
                    features=x.shape[1],
                    lag_r2=1 - np.mean((lag[use] - geom[use]) ** 2) / lag[use].var(),
                    beta=beta[use].mean(),
                    base=a.mean(),
                    plus_lag=b.mean(),
                    added_lag=delta,
                    low=lo,
                    high=hi,
                    positive=(np.bincount(group, a - b) > 0).sum(),
                    control_gain=control,
                    control_low=cl,
                    control_high=ch,
                    vs_state_lag=joint,
                    joint_low=jl,
                    joint_high=jh,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gappack.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
