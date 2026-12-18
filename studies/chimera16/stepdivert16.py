"""Does turning toward a step precede damage by a better aligned rival?

Use onset yaw and fixed horizontal bearings, not actual gaze. Keep the
latest qualifying opposing step per live listener and cutoff. Outcomes
begin at the cutoff, after the complete half-second response interval.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/chimera16")


def links(d, h):
    rows = []
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as cache:
            onset, pose = cache["onset"], cache["pose"]
        a, b = np.where(onset[..., 0] > 0)
        r = ix[a]
        v = pose[a, b].transpose(0, 2, 1, 3)
        lag, radius = onset[a, b, :2].T
        assert ((lag > 32) & (lag <= 128)).all()
        step = onset[a, b, 2:]
        dist = np.linalg.norm(step[:, None] - v[:, :, 1, 1:4], axis=2)
        alive = h[r, -1, :, 5] > 0
        eligible = (
            alive & (v[..., 0] > 0).all(2) & (dist <= radius[:, None]) & ((np.arange(10) // 5) != b[:, None] // 5)
        )
        g, i = np.where(eligible)
        j = b[g]
        x = v[g, i]
        loc = v[g, :, 1, 1:4].copy()
        k = np.arange(len(i))
        loc[k, j] = step[g]
        delta = loc - x[:, None, 1, 1:4]
        bearing = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))
        err = abs((x[:, None, :, 4] - bearing[:, :, None] + 180) % 360 - 180)
        src = err[k, j]
        # Choose at onset, before the response. No future damage or death labels.
        rivals = (v[g, :, 1, 0] > 0) & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
        initial = np.where(rivals, err[:, :, 1], np.inf)
        other = initial.argmin(1)
        rival = err[k, other]
        keep = (initial.min(1) < src[:, 1]) & (v[g, j, 1, 0] > 0)
        rec = pd.DataFrame(
            dict(
                series=series,
                demo=demo,
                window=r[g],
                listener=i,
                source=j,
                rival=other,
                lag=lag[g],
                distance=dist[g, i],
                angle=src[:, 1],
                target=rival[:, 1],
                gap=np.linalg.norm(delta[k, other], axis=1),
                prior=src[:, 0] - src[:, 1],
                prior_away=rival[:, 1] - rival[:, 0],
                toward=src[:, 1] - src[:, 3],
                away=rival[:, 3] - rival[:, 1],
                rival_live=alive[g, other],
                stable=(x[:, :, 0] == x[:, 1:2, 0]).all(1),
            )
        )
        rows.append(rec[keep])
    f = pd.concat(rows, ignore_index=True)
    return f.sort_values(["lag", "distance"]).drop_duplicates(["window", "listener"]).reset_index(drop=True)


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    h = np.load(base / "history.npy", mmap_mode="r")
    f = links(d, h)
    r, i, j, b = f[["window", "listener", "source", "rival"]].to_numpy().T
    assert ((i // 5 != j // 5) & (b // 5 == j // 5) & (b != j)).all()
    y = np.load(OUT / "outcomes-local.npz")["damage"][r, :, i]
    t = np.where(y > 0, y, 999)
    first = t.min(1)
    unique = (t == first[:, None]).sum(1) == 1
    attacker = t.argmin(1)
    flags = np.load(OUT / "pulsefeatures-local.npz")["core"][r, i * 5 + j % 5, :3]
    blocked = flags[:, 2] > 0
    # Match a different round in the same series and side, without reuse.
    turn = (f.toward >= 10) & (f.away >= 10)
    f["round_id"] = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    matched = np.zeros(len(f), bool)
    for _, g in f.groupby(["series", f.listener // 5]):
        a, control = g[turn.loc[g.index]], g[~turn.loc[g.index]]

        def diff(key, a=a, control=control):
            return abs(a[key].to_numpy()[:, None] - control[key].to_numpy())

        limits = [diff("angle") / 25, diff("target") / 15, diff("distance") / 250, diff("gap") / 400]
        eligible = (diff("round_id") > 0) & (np.maximum.reduce(limits) <= 1)
        u, v = np.where(eligible)
        for z in np.argsort(sum(limits)[u, v]):
            left, right = a.index[u[z]], control.index[v[z]]
            if not matched[left] and not matched[right]:
                matched[left] = matched[right] = True
    report = []
    for seconds in [2, 5]:
        hit = first <= seconds * 64
        f["hit"] = hit
        f["from_rival"] = hit & unique & (attacker == b)
        f["from_source"] = hit & unique & (attacker == j)
        f["any_rival"] = t[np.arange(len(f)), b] <= seconds * 64

        turn = (f.toward >= 10) & (f.away >= 10)
        prior = (f.prior >= 10) & (f.prior_away >= 10)
        near = (f.target <= 30) & (f.gap <= 1100)
        for sample, ok in dict(
            matched=matched, all=f.lag > 0, near=near, stable=near & f.stable, blocked=blocked, alive=f.rival_live
        ).items():
            for label, flag in dict(
                divert=turn,
                other=~turn,
                prior=prior,
                prior_other=~prior,
                toward_only=(f.toward >= 10) & (f.away < 10),
                reverse=(f.toward <= -10) & (f.away <= -10),
            ).items():
                g = f[ok & flag]
                if g.empty:
                    continue
                report.append(
                    dict(
                        seconds=seconds,
                        sample=sample,
                        group=label,
                        links=len(g),
                        windows=g.window.nunique(),
                        series=g.series.nunique(),
                        initial=g.angle.mean(),
                        rival_angle=g.target.mean(),
                        distance=g.distance.mean(),
                        rival_distance=g.gap.mean(),
                        rival_alive=g.rival_live.sum(),
                        hits=g.hit.sum(),
                        rival_first=g.from_rival.sum(),
                        source_first=g.from_source.sum(),
                        rival_any=g.any_rival.sum(),
                        posthumous=(g.any_rival & ~g.rival_live).sum(),
                        rate=g.from_rival.mean(),
                        per_series=g.groupby("series").from_rival.mean().mean(),
                    )
                )
    table = pd.DataFrame(report)
    table.to_csv(OUT / "stepdivert.csv", index=False)
    print(table[table["sample"].isin(["matched"])].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
