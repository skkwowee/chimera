"""Development-only C4 carrier progress, one observation per cutoff.

Stable C4 over 2s, with historical site estimates. Hold the site nearest
at -2s fixed and compare distance gains in adjacent seconds. Case is any
surviving opposing blocked in-radius step onset 48..80 ticks before cutoff.
Controls have sound coverage and no recorded CT step 32..95 ticks before
cutoff. Nearest control with replacement, different round, same development
subset and clock phase. Progress and movement in the first second can
overlap onset by up to 0.25s. No inference of hearing, intent or causation.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "forkpath-local.npz") as fork:
        known = fork["source"]
        assert (known < d["round"].to_numpy()).all()
        routes = fork["dist"]
    with np.load(OUT / "demosound-local.npz") as f:
        covered = f["available"]
        silent = ~f["events"][:, -3:-1, 5:, 1, 0].any((1, 2))
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :5, 0]
    stable = (c.sum(2) == 1).all(1) & (c == c[:, :1]).all((1, 2))
    r = np.flatnonzero(stable & covered & (known > 0) & (h[:, -1, 0, 13] == 0))
    i = c[r, 0].argmax(1)
    assert (h[r, -1, i, 5] > 0).all()
    site = routes[r, :, 0, i, 0].argmin(1)
    path = routes[r, site, :, i, 0]
    pre, post = -np.diff(path, axis=1).T
    line = routes[r, site, :, i, 1]
    straight = -np.diff(line, axis=1)
    pos = h[r, -5:, i, :2]
    speeds = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    move = speeds[:, :2].sum(1)
    after = speeds[:, 2:].sum(1)
    x = np.load(OUT / "pulsefeatures-local.npz")["core"][r[:, None], 5 * i[:, None] + np.arange(5)]
    case = ((x[..., 2] > 0) & (abs(x[..., 4] * 128 - 64) <= 16)).any(1)
    control = silent[r]
    assert not (case & control).any()
    sec = d.seconds.to_numpy()[r] - 1
    late = sec >= 60
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    maps = d["map"].to_numpy()[r]
    ct = h[r, -4, 5:]
    gap = np.linalg.norm(ct[:, :, :3] - h[r, -4, i, None, :3], axis=2)
    nearest = np.where(ct[:, :, 5] > 0, gap, np.inf).min(1)
    rows = []
    for mode in ["pace", "enemy", "map", "map_enemy"]:
        pairs = []
        for a in np.flatnonzero(case):
            pool = control & (late == late[a]) & ((r < n) == (r[a] < n)) & (rounds != rounds[a])
            if "map" in mode:
                pool &= maps == maps[a]
            b = np.flatnonzero(pool)
            cost = np.column_stack(
                [
                    abs(pre[b] - pre[a]) / 30,
                    abs(move[b] - move[a]) / 35,
                    abs(path[b, 0] - path[a, 0]) / 350,
                    abs(sec[b] - sec[a]) / 20,
                ]
            )
            if "enemy" in mode:
                cost = np.column_stack([cost, abs(nearest[b] - nearest[a]) / 300])
            good = cost.max(1) <= 1
            if good.any():
                pairs.append([a, b[good][(cost[good] ** 2).sum(1).argmin()]])
        left, right = np.array(pairs).T
        for phase, flag in [("early", ~late), ("late", late)]:
            for split, base in [("pooled", r >= 0), ("scored", r < n), ("extra", r >= n)]:
                m = flag[left] & base[left]
                if not m.any():
                    continue
                for arm, ix in [("step", left[m]), ("silent", right[m])]:
                    rows.append(
                        dict(
                            mode=mode,
                            phase=phase,
                            split=split,
                            arm=arm,
                            available=(case & flag & base).sum(),
                            pairs=len(ix),
                            unique=len(np.unique(ix)),
                            distance=path[ix, 0].mean(),
                            nearest=nearest[ix].mean(),
                            pre=pre[ix].mean(),
                            post=post[ix].mean(),
                            change=(post[ix] - pre[ix]).mean(),
                            clipped=(post[ix].clip(-250, 250) - pre[ix].clip(-250, 250)).mean(),
                            straight_change=(straight[ix, 1] - straight[ix, 0]).mean(),
                            movement=move[ix].mean(),
                            later_movement=after[ix].mean(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "carrierpace.csv", index=False, float_format="%.6f")
    print(df[(df.split == "pooled") | (df["mode"] == "enemy")].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
