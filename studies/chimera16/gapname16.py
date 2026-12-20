"""Rank directed pairs on fixed spectator warnings. Train on attributable
first hits only. Never use conditional rankings as calibrated probabilities.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit


def dataset():
    d, h, _, _ = development()
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    alive = h[:, -1, :, 5] > 0
    r = np.flatnonzero((alive.reshape(-1, 2, 5).sum(2) >= 2).all(1) & ~fire[:, -1].any(1))
    shot = np.load(OUT / "nextfire-local.npy")[r]
    shot = np.where(shot > 0, shot, 193)
    hit = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    hit = np.where(hit > 0, hit, 193)
    first = shot.min(1)
    damage = hit.min((1, 2))
    unique = ((shot == first[:, None]).sum(1) == 1) & ((hit == damage[:, None, None]).sum((1, 2)) == 1)
    target = unique & (first >= 32) & (first <= damage) & (damage <= 192) & (shot.argmin(1) == hit.min(2).argmin(1))
    actor = shot.argmin(1)
    victim = hit.min(1).argmin(1)
    x = h[r, -1]
    live = alive[r]
    side = np.arange(10) // 5
    mask = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    e, i, j = np.where(mask)
    assert mask[target, actor[target], victim[target]].all()
    aim = np.exp(-degrees(x) / 15)
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-dist / 800)
    speed = np.linalg.norm(x[:, :, :2] - h[r, -2, :, :2], axis=2) / 125
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"][r, -1]
    smoke = view["smoke"][r, -1]
    rays = np.load(OUT / "projectray-local.npy", mmap_mode="r")[r]
    steps = np.load(OUT / "demosound-local.npz")["events"][r, -1, :, 1, 0]

    def role(a, b):
        return np.c_[
            a >= 5,
            x[e, a, 5],
            x[e, a, 7],
            speed[e, a],
            aim[e, a, b],
            seen[e, a, b],
            smoke[e, a, b],
            steps[e, a],
            aim[e, a, b] * near[e, a, b],
        ]

    base = np.c_[near[e, i, j], role(i, j), role(j, i)]

    def projected(k):
        return np.column_stack(
            [
                base,
                *[
                    rays[e, a, b, k, t] * v
                    for a, b in [(i, j), (j, i)]
                    for t in (0, 1)
                    for v in (1, aim[e, a, b], near[e, a, b])
                ],
            ]
        )

    features = dict(state=base, forward=projected(0), reverse=projected(1))
    label = (actor[e] == i) & (victim[e] == j)
    return d, h, r, shot, target, actor, victim, e, i, j, aim, near, features, label


def main():
    d, _, r, shot, target, actor, _, e, i, j, aim, near, features, label = dataset()
    first = shot.min(1)
    test = r < len(load_forecasts()[0])
    frame = d.iloc[r[test]]
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapwarning-{split}-local.npz")
        np.testing.assert_array_equal(z["r"], r[test])
        calls = choose(rd, frame.seconds.to_numpy(), z["multi_state"] >= 0.3)
        assert np.array_equal(np.flatnonzero(test), np.arange(test.sum()))
        pred = {key: np.full(len(e), np.nan) for key in features}
        for _, _, tr, te in folds(d, split == "maps"):
            a = (np.isin(r, tr) & target)[e]
            b = np.isin(r, te)[e]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[e[a]]]) & set(d.series.iloc[r[e[b]]])
            for key, f in features.items():
                pred[key][b] = fit(f, label, a, b)
        pred.update(aim=aim[e, i, j], nearest=near[e, i, j], aligned=aim[e, i, j] * near[e, i, j])
        chosen = {}
        for key, p in pred.items():
            assert np.isfinite(p[test[e]]).all()
            # Break symmetric distance ties with aim.
            order = np.lexsort((-aim[e, i, j], -p, e))
            chosen[key] = order[np.r_[0, np.cumsum(np.bincount(e))[:-1]]][calls]
        good = target[calls]
        group = pd.factorize(frame.series.iloc[calls])[0]
        n = group.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for key, idx in chosen.items():
            correct = good & label[idx]
            delta = correct.astype(int) - (good & label[chosen["aligned"]])
            diff = w @ np.bincount(group, delta) / (w @ np.bincount(group))
            rows.append(
                dict(
                    split=split,
                    model=key,
                    calls=len(calls),
                    possible=good.sum(),
                    shooter=(good & (actor[calls] == i[idx])).sum(),
                    pair=correct.sum(),
                    precision=correct.mean(),
                    lead=np.median(first[calls[correct]]) / 64,
                    gain=delta.mean(),
                    low=np.quantile(diff, 0.025),
                    high=np.quantile(diff, 0.975),
                )
            )
        np.savez(
            OUT / f"gapname-{split}-local.npz",
            r=r[calls],
            target=good,
            **{key: np.c_[i[q], j[q]] for key, q in chosen.items()},
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapname.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
