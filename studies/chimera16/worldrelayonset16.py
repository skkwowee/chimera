"""Retrospective blocked opponent turns at regular development clocks."""

import numpy as np
import pandas as pd
from estuarygrid16 import OUT, development, read
from worldpreaim16 import fit


def wrap(v):
    return (v + 180) % 360 - 180


def data():
    z = read()
    old, now, after = z["x"][:, [0, 1, 5]].transpose(1, 0, 2, 3)
    n = len(now)
    t = z["tick"] - 32
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    steps = np.zeros((n, 10, 3), bool)
    for u, (key, clock) in enumerate(zip(z["r"], t, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, _, _, kind, _ = log[lo:hi].T
        dt = clock - tick
        valid = (kind == 3) & (p >= 0) & (p < 10)
        for h, (a, b) in enumerate([(0, 8), (8, 40), (40, 48)]):
            steps[u, p[valid & (dt >= a) & (dt < b)], h] = True
    delta = now[:, None, :, :3] - now[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=3)
    bearing = np.degrees(np.arctan2(delta[:, :, :, 1], delta[:, :, :, 0]))
    gap = wrap(bearing - now[:, :, None, 3])
    slots = np.arange(10) // 5
    live = z["live"]
    ok = (
        (slots[:, None] != slots[None, :])
        & live[:, :, None]
        & live[:, None, :]
        & ~z["wall"][:, 0]
        & (dist <= 1200)
        & (dist >= 50)
        & (abs(gap) >= 30)
        & (abs(gap) <= 150)
    )
    # Pick by geometry before inspecting the step indicator.
    r, i = np.where(ok.any(2))
    j = np.where(ok[r, i], dist[r, i], np.inf).argmin(1)
    keep = ~steps[r, j, 1] & ~z["emit"][r, 0, j, 0].astype(bool) & ~z["emit"][r, 0, i, 0].astype(bool)
    r, i, j = [a[keep] for a in [r, i, j]]
    g = gap[r, i, j]
    yaw = now[r, i, 3]
    change = wrap(after[r, i, 3] - yaw)
    prior = wrap(yaw - old[r, i, 3])
    y = abs(g) - abs(wrap(g - change)) >= 15
    opposite = abs(g) - abs(wrap(-g - change)) >= 15

    def movement(a):
        v = now[r, a, :2] - old[r, a, :2]
        speed = np.linalg.norm(v, axis=1) * 2
        direction = delta[r, i, j, :2]
        radial = (v * direction).sum(1) / np.linalg.norm(direction, axis=1).clip(min=1)
        return np.c_[speed / 250, speed > 140, speed > 200, radial / 125, now[r, a, 11]]

    near = np.exp(-dist[r, i, j] / 600)
    base = np.c_[
        np.ones(len(r)),
        i < 5,
        near,
        abs(g) / 180,
        np.sign(g) * prior / 90,
        abs(prior) / 90,
        now[r, i, 14] > 0,
        movement(i),
        movement(j),
    ]
    onset = steps[r, j, 0]
    stale = steps[r, j, 2]

    def add(cue):
        return np.c_[base, cue, cue * near]

    quiet = ~z["wall"][r, 1, i, j] & ~z["emit"][r, 1, :, 0].any(1)
    return (
        development()[0].iloc[z["row"][r]].reset_index(drop=True),
        z["r"][r],
        dict(base=base, onset=add(onset), stale=add(stale)),
        onset,
        y,
        opposite,
        quiet,
    )


def run():
    d, r, bank, onset, y, opposite, quiet = data()
    rows = []
    for scope, mask in [("all", np.ones(len(r), bool)), ("quiet", quiet)]:
        sub = d[mask]
        s = np.unique(sub.series, return_inverse=True)[1]
        teams = sub.pair.str.split("|", regex=False)
        _, idx, count = np.unique(r[mask], return_inverse=True, return_counts=True)
        w = 1 / count[idx]
        sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

        def boot(v, s=s, sample=sample):
            return np.bincount(s, weights=v)[sample].sum(1)

        for split, fold in [("series", s % 5), ("map", sub["map"].to_numpy()), ("team", sub.pair.to_numpy())]:
            masks = []
            for f in np.unique(fold):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
                masks.append((tr, te))
            for task, target in [("toward", y), ("mirror", opposite)]:
                truth = target[mask]
                cue = onset[mask]
                preds = {k: fit(x[mask], truth, None, s, masks=masks, sample_weight=w) for k, x in bank.items()}
                losses = {k: (p - truth) ** 2 for k, p in preds.items()}
                for name in ["onset", "stale"]:
                    diff = losses[name] - losses["base"]
                    lo, hi = np.quantile(boot(w * diff) / boot(w), [0.025, 0.975])
                    rows.append(
                        dict(
                            scope=scope,
                            split=split,
                            task=task,
                            model=name,
                            n=len(s),
                            onsets=cue.sum(),
                            rate=truth[cue].mean(),
                            expected_base=preds["base"][cue].mean(),
                            expected_model=preds[name][cue].mean(),
                            control=truth[~cue].mean(),
                            brier=np.average(losses[name], weights=w),
                            delta=np.average(diff, weights=w),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df[df.model == "onset"].to_string(index=False))
    df.to_csv(OUT / "worldrelayonset16_scores.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
