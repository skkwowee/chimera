"""Predict the teammate who trades a preplant gun death. Development spectator only."""

import numpy as np
import pandas as pd
from worldassistmove16 import project, strides
from worldpreaim16 import OFF, OUT, ROOT, degrees, development, rays
from worldteamtrade16 import joint


def load():
    d = development()[0]
    parts = []
    for (series, demo), ids in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            assert np.isin(z["r"], ids).all()
            parts.append(
                [z[key] for key in ("r", "t", "p", "w", "start", "remaining", "plant")]
                + [z["x"][:, np.isin(OFF, [-16, 0])]]
            )
    r, t, k, v, start, left, plant, x = [np.concatenate(a) for a in zip(*parts, strict=True)]
    live = x[:, 1, :, 5] > 0
    allowed = live & (np.arange(10) // 5 != k[:, None] // 5)
    q = np.arange(len(r))
    keep = live[q, k] & ~live[q, v] & allowed.any(1)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    assert (np.diff(log[:, 0]) >= 0).all()
    y = np.full(len(r), 10)
    delay = np.full(len(r), 999)
    fire = np.zeros((len(r), 10))
    for j in np.flatnonzero(keep):
        lo, hi = np.searchsorted(log[:, 0], [r[j], r[j] + 1])
        _, stamp, s, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - t[j]
        valid = (s >= 0) & (s < 10)
        death = kind == 1
        assert (death & (dt == 0) & (s == k[j]) & (b == v[j])).any()
        if (death & (dt == 0)).sum() != 1:
            keep[j] = False
            continue
        shot = valid & (kind == 2) & (gun == 1) & (dt <= 0) & (dt > -32)
        np.maximum.at(fire[j], s[shot], np.exp(dt[shot] / 8))
        reply = death & valid & (b == k[j]) & (s // 5 == v[j] // 5) & (s != v[j]) & (dt > 0) & (dt <= min(320, left[j]))
        assert reply.sum() <= 1
        if reply.any():
            y[j] = s[reply].item()
            delay[j] = dt[reply].item()
            if not allowed[j, y[j]]:
                print("ineligible return", gun[reply], delay[j], x[j, :, y[j], 5], dt[death & (b == y[j])])
                y[j] = 10
                delay[j] = 999
    print("all, eligible, rapid, five", len(r), keep.sum(), (delay <= 64).sum(), (delay <= 320).sum(), flush=True)
    return (
        d.iloc[r[keep]]
        .reset_index(drop=True)
        .assign(
            plant_tick=plant[keep],
            kill_row=r[keep],
            kill_tick=t[keep],
            fallen=v[keep],
            round_start=start[keep],
            round_end=t[keep] + left[keep],
        ),
        x[keep, 0],
        x[keep, 1],
        k[keep],
        (t - start)[keep],
        allowed[keep],
        fire[keep],
        y[keep],
        delay[keep],
    )


def main(*, extension=None):
    d, past, now, k, age, allowed, fire, y, delay = load()
    n = len(d)
    row = np.arange(n)
    u, i = np.where(allowed)
    j = k[u]
    valid, step, own, left, peer = strides(u, i, allowed, past, now)
    zero = np.zeros_like(own)
    other = step[u, j]
    proj = project(
        d,
        u,
        i,
        k,
        now,
        np.stack([left, -left, own, zero, own], 1),
        target=np.stack([zero, zero, zero, other, other], 1),
    )
    wall, fog = rays(d, now, age / 64)
    access = wall & ~fog & (now[:, :, 14, None] < 0.1)
    angle = degrees(now)

    def aim(a):
        def lock(src, dst):
            return access[u, src, dst] * np.exp(-angle[u, src, dst] / 16)

        return np.c_[lock(a, j), lock(j, a)]

    def status(a):
        return np.c_[
            now[u, a, 5] / 100,
            now[u, a, 7] / 5000,
            now[u, a, 8].clip(0, 30) / 30,
            now[u, a, 9],
            fire[u, a],
            valid[u, a],
            np.linalg.norm(step[u, a], axis=1) / 31.25,
        ]

    dist = np.linalg.norm(now[u, i, :3] - now[u, j, :3], axis=1)
    base = np.c_[
        np.ones(len(u)), np.exp(-dist / 600), allowed.sum(1)[u], status(i), status(j), access[u, i, j], access[u, j, i]
    ]
    sight = np.c_[base, aim(i)]
    designs = dict(
        base=base,
        aim=sight,
        swap=np.c_[base, aim(peer)],
        corner=np.c_[sight, proj[:, :2].reshape(len(u), -1)],
        paths=np.c_[sight, proj.reshape(len(u), -1)],
    )
    if extension is not None:
        return extension(d, u, i, k, now, own, other, step[u, peer], designs, y, delay)
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:
        for end in (64, 320):
            truth = np.where(delay <= end, y, 10)
            losses = {}
            for name, z in designs.items():
                p = joint(z, u, i, truth, series, fold)
                pick = p[:, :10].argmax(1)
                assert allowed[row, pick].all()
                prob = p[row, pick]
                loss = -np.log(p[row, truth])
                losses[name] = loss
                ref = dict(base="base", aim="base", swap="aim", corner="aim", paths="corner")[name]
                diff = loss - losses[ref]
                sums = np.bincount(ids, weights=diff)
                low, high = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                for volume in (0.05, 0.1, 0.2):
                    calls = []
                    for f in np.unique(fold):
                        pool = row[fold == f]
                        calls.extend(pool[np.argsort(-prob[pool], kind="stable")[: round(len(pool) * volume)]])
                    c = np.asarray(calls)
                    good = pick[c] == truth[c]
                    rows.append(
                        dict(
                            split=split,
                            end=end,
                            model=name,
                            ref=ref,
                            n=n,
                            events=(truth < 10).sum(),
                            loss=loss.mean(),
                            delta=diff.mean(),
                            low=low,
                            high=high,
                            brier=np.mean((1 - p[:, 10] - (truth < 10)) ** 2),
                            volume=volume,
                            calls=len(c),
                            expected=prob[c].sum(),
                            correct=good.sum(),
                            half=(good & (delay[c] >= 32)).sum(),
                            wrong=(~good & (truth[c] < 10)).sum(),
                            none=(truth[c] == 10).sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("volume==.1").to_string(index=False))
    df.to_csv(OUT / "worldreturnangle16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
