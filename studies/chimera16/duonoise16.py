"""Forecast whether the earliest two distinct shooters on a quiet side
both first fire 32..192 ticks after cutoff. Any earlier shot is a miss.

Spectator estimates only. Gunfire is any opponent firearm discharge,
without an audibility assumption. Step reach counts living allies inside
a recorded radius using the latest message per source per half second
and interpolated listener positions. Neither cue guarantees perception.
Silence means neither proxy present. Fit timing controls on identical rows.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from impactoccur16 import fit
from order16 import interval, weights


def data(d, h):
    live = h[:, -1, :, 5] > 0
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    count = live.reshape(-1, 2, 5).sum(2)
    r, s = np.where((count >= 2) & ~fire[:, -1].reshape(-1, 2, 5).any(2))
    a = r[:, None]
    ally = s[:, None] * 5 + np.arange(5)
    enemy = (1 - s[:, None]) * 5 + np.arange(5)
    alive = live[a, ally]
    times = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[a, ally]
    assert not times[~alive].any()
    order = np.sort(np.where(times > 0, times, 193), axis=1)
    early = order[:, 0] < 32
    y = ~early & (order[:, 1] <= 192)
    x = h[a, -1, ally]
    move = np.linalg.norm(x[:, :, :2] - h[a, -2, ally, :2], axis=2) * alive
    clock = d.seconds.to_numpy()[r] / 100
    base = np.c_[
        s,
        clock,
        clock**2,
        x[:, 0, 13],
        count[r, s],
        count[r, 1 - s],
        move.sum(1),
        move.max(1),
        x[:, :, 5].sum(1),
        (h[a, -3, ally, 5] > x[:, :, 5]).sum(1),
        fire[a, -2, ally].sum(1),
    ]
    delta = x[:, :, None, :3] - h[a, -1, enemy, :3][:, None]
    valid = alive[:, :, None] & live[a, enemy][:, None, :]
    prox = np.exp(-np.linalg.norm(delta, axis=3) / 800) * valid
    sight = np.load(OUT / "pastview-local.npz")["possible"][r, -1]
    row = np.arange(len(r))[:, None, None]
    sees = sight[row, ally[:, :, None], enemy[:, None, :]]
    seen = sight[row, enemy[:, None, :], ally[:, :, None]]
    state = np.c_[base, prox.max((1, 2)), prox.sum((1, 2)), sees.sum((1, 2)), seen.sum((1, 2))]
    events = np.load(OUT / "demosound-local.npz")["events"]

    def cue(t):
        shot = fire[a, t, enemy]
        step = events[a, t, enemy, 1]
        lag = step[:, None, :, 1, None] / 32
        loc = h[a, t, ally, :3][:, :, None] * (1 - lag) + h[a, t - 1, ally, :3][:, :, None] * lag
        dist = np.linalg.norm(loc - step[:, None, :, 3:6], axis=3)
        reach = alive[:, :, None] & (step[:, None, :, 0] > 0) & (dist <= step[:, None, :, 2])
        return np.c_[shot.any(1), shot.sum(1), reach.any((1, 2)), reach.any(2).sum(1), step[:, :, 0].sum(1)]

    now, prior = cue(-1), cue(-2)
    return (
        r,
        y,
        early,
        now,
        prior,
        dict(
            base=base,
            state=state,
            fire=np.c_[state, now[:, :2]],
            emitted=np.c_[state, now[:, 4]],
            steps=np.c_[state, now[:, 2:]],
            both=np.c_[state, now],
            lag=np.c_[state, prior],
            history=np.c_[state, prior, now],
            simple=np.c_[base, now],
        ),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, y, early, now, prior, x = data(d, h)
    c = (r < n).sum()
    assert c == 20319 and (r[:c] < n).all()
    f = d.iloc[r[:c]].reset_index(drop=True)
    w = weights(f)
    rows = []
    for age, z in [("now", now), ("prior", prior)]:
        fire, step = z[:c, 0] > 0, z[:c, 2] > 0
        for label, m in dict(silence=~(fire | step), fire=fire & ~step, steps=step & ~fire, both=fire & step).items():
            rows.append(
                dict(
                    split=age,
                    model=label,
                    n=m.sum(),
                    events=y[:c][m].sum(),
                    rate=y[:c][m].mean(),
                    early=early[:c][m].mean(),
                )
            )
    for split in ("teams", "maps"):
        pred = {k: np.full(c, np.nan) for k in x}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(r, tr))
            b = np.flatnonzero(np.isin(r, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            for k, v in x.items():
                assert np.isnan(pred[k][b]).all()
                pred[k][b] = fit(v, y, a, b)
        for k, ctrl in [
            ("simple", "base"),
            ("fire", "state"),
            ("steps", "state"),
            ("steps", "emitted"),
            ("both", "state"),
            ("both", "lag"),
            ("history", "lag"),
        ]:
            p, q = pred[k], pred[ctrl]
            assert np.isfinite(p + q).all()
            loss = (y[:c] - p) ** 2
            rows.append(
                dict(
                    split=split,
                    model=k,
                    control=ctrl,
                    n=c,
                    events=y[:c].sum(),
                    rate=y[:c].mean(),
                    weighted_rate=w @ y[:c],
                    mean=w @ p,
                    brier=w @ loss,
                    **interval(f, w, (y[:c] - q) ** 2 - loss),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "duonoise.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
