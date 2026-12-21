"""Development-only, retrospective yaw and future damage in gapcue openings.

Quiet projected lane pairs with neither endpoint firing or having sampled
sight in preceding 2 s. Keep exactly one in-radius step direction. All
windows selected at cutoff, never by subsequent events. Survival, route
and silence through cutoff are post-step selection, so yaw is descriptive.
Steps are last recorded per source in each 32-tick bin. No receipt label.

For damage, compare with other-round lane pairs without in-radius steps,
orienting their slots by the same source side. Match cutoff speed of each
player, separation, closing and aim, with replacement. Repeated controls
and correlated alerts warrant caution. Same-series matches for bootstrap.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    z = np.load(OUT / "gaplanes-maps-local.npz")
    r, i, j = [z[k][z["quiet_forward"]] for k in ("r", "i", "j")]
    assert r.max() < len(d)
    sound = np.load(OUT / "demosound-local.npz")
    assert sound["available"][r].all()
    events = sound["events"][r, -4:, :, 1]
    cues = steps(h, r, events)
    idx = np.arange(len(r))
    ab = cues[idx, :, i, j]
    ba = cues[idx, :, j, i]
    a, b = (ab > 0).any(1), (ba > 0).any(1)
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    shot = np.load(OUT / "fireclock-local.npz")["age"]
    quiet = (shot[r, i] < 0) & (shot[r, j] < 0) & ~(seen[r, -5:-1, i, j] | seen[r, -5:-1, j, i]).any(1)
    use = quiet & (a ^ b)
    control = quiet & ~(a | b)
    assert use.sum() == 538
    src = np.where(a, i, j)
    dst = np.where(a, j, i)
    lag = np.where(a[:, None], ab, ba).astype(int)
    group = pd.factorize(d.series.iloc[r])[0]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    n = group.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    rows = []

    def record(label, metric, ids, first, second, others=None):
        g = group[ids]
        count = boot @ np.bincount(g, minlength=n)
        draw = boot @ np.bincount(g, weights=first - second, minlength=n)
        lo, hi = np.quantile(draw[count > 0] / count[count > 0], [0.025, 0.975])
        rows.append(
            dict(
                scope=label,
                metric=metric,
                pairs=len(ids),
                rounds=np.unique(rd[ids]).size,
                series=np.unique(g).size,
                distinct_controls=np.unique(others).size if others is not None else np.nan,
                observed=first.mean(),
                reference=second.mean(),
                diff=(first - second).mean(),
                low=lo,
                high=hi,
            )
        )

    # Equal 0.5 s intervals around last strict pre-step 8 Hz pose. End
    # 24..31 ticks after emission. Freeze source bearing at emission.
    pose = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    oldest = lag.max(1)
    ix = np.flatnonzero(use & (oldest >= 32) & (oldest < 96))
    t = 15 - oldest[ix] // 8
    assert ((16 - t) * 8 > oldest[ix]).all() and (t >= 4).all() and (t + 4 <= 16).all()
    loc = pose[r[ix], t, dst[ix]]
    old = pose[r[ix], t - 4, dst[ix]]
    end = pose[r[ix], t + 4, dst[ix]]
    active = (loc[:, 5] > 0) & (old[:, 5] > 0) & (end[:, 5] > 0)
    emitter = events[ix, lag[ix].argmax(1), src[ix], 3:]
    delta = emitter[:, :2] - loc[:, :2]
    yaw = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))

    def err(x):
        return np.abs((x[:, 3] - yaw + 180) % 360 - 180)

    pre = err(old) - err(loc)
    post = err(loc) - err(end)
    speed = 2 * np.linalg.norm(loc[:, :2] - old[:, :2], axis=1)
    for key, m in dict(
        all=active,
        slow=active & (speed < 75),
        moving=active & (speed >= 75),
        one_bin=active & ((lag[ix] > 0).sum(1) == 1),
    ).items():
        record(key, "yaw_deg_post_vs_pre", ix[m], post[m], pre[m])
        record(key, "turn15_post_vs_pre", ix[m], (post[m] >= 15).astype(float), (pre[m] >= 15).astype(float))
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")

    def result(s, l):
        hit = gun[r, l, s, 0]
        hurt = gun[r, s, l, 0]
        x = np.where((hit > 0) & (hit <= 192), hit, 193)
        y = np.where((hurt > 0) & (hurt <= 192), hurt, 193)
        return (x < y).astype(float), (y < x).astype(float)

    hit, hurt = result(src, dst)
    for name, m in dict(all=use, T_listener=use & (dst < 5), CT_listener=use & (dst >= 5)).items():
        record(name, "listener_vs_source_first", idx[m], hit[m], hurt[m])
    x = h[r, -1]
    speed = 2 * np.linalg.norm(x[:, :, :2] - h[r, -2, :, :2], axis=2)
    angles = degrees(x)

    def features(s, l):
        diff = x[idx, s, :3] - x[idx, l, :3]
        gap = np.linalg.norm(diff, axis=1)
        before = np.linalg.norm(h[r, -2, s, :3] - h[r, -2, l, :3], axis=1)
        return np.c_[
            speed[idx, s] / 60,
            speed[idx, l] / 60,
            gap / 250,
            (before - gap) / 70,
            angles[idx, s, l] / 30,
            angles[idx, l, s] / 30,
        ]

    for cols, mode in [(4, "motion"), (6, "motion_aim"), (6, "tight")]:
        left, right = [], []
        for side in (0, 1):
            s, l = (i, j) if side == 0 else (j, i)
            f = features(s, l)[:, :cols]
            pool = idx[control]
            for u in idx[use & (src // 5 == side)]:
                q = pool[(group[pool] == group[u]) & (rd[pool] != rd[u])]
                if mode == "tight":
                    q = q[(np.abs(f[q, :2] - f[u, :2]) <= 1 / 3).all(1)]
                if len(q):
                    dist = np.abs(f[q] - f[u])
                    v = np.argmin((dist**2).sum(1))
                    if dist[v].max() <= 1.5:
                        left.append(u)
                        right.append(q[v])
        u, q = np.array(left), np.array(right)
        swap = src[u] >= 5
        win, lose = result(i, j)
        c = np.where(swap, lose[q], win[q])
        e = np.where(swap, win[q], lose[q])
        record(mode, "listener_first_vs_control", u, hit[u], c, q)
        record(mode, "source_first_vs_control", u, hurt[u], e, q)
        record(mode, "net_vs_control", u, hit[u] - hurt[u], c - e, q)
        record(mode, "listener_speed", u, speed[u, dst[u]], speed[q, np.where(swap, i[q], j[q])], q)
        record(mode, "source_speed", u, speed[u, src[u]], speed[q, np.where(swap, j[q], i[q])], q)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapcueturn.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
