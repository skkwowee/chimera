"""Yarrow. Integrate predicted turn paths on every eligible pause.

Sum Brier across classes including null, then average across live
players in the specified subgroup and finally across eligible pauses.
A late contact is the first uniquely directed damage exchange at
+33..128 after decision. A turn toward an opponent is a qualifying
yaw change with the same sign as that opponent's initial bearing
when the latter is 20..150 degrees from the current crosshair.
This does not require a screen or eventual alignment. Paths with
no late event remain negatives in every subgroup. Turn forecasts
score the four outcomes early exchange, left, right or neither.
Direct omits turn supervision so skip its turn-dependent metrics.
Series-resampled intervals treat predictions as fixed.
"""

import numpy as np
import pandas as pd
from rubyscore16 import bootstrap, development
from yarrownet16 import MAIN, OUT, SPLITS, TEST, K, V, load, path, targets


def read(z, s, key, source=path):
    with np.load(source(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
    return i, p[:, :2830].reshape(-1, 10, 283), p[:, -1]


def truth(z, t, i):
    h = t["code"][i].copy()
    h[(h < 140) & (t["lag"][i] == 32)] -= 70
    return np.where(h < 70, h, h + z["turn"][i] * 71)


def split(p):
    a = p[:, :, :70].reshape(-1, 10, 2, 5, 7)
    b = p[:, :, 70:].reshape(-1, 10, 3, 71)
    return a, b[:, :, :, :70].reshape(-1, 10, 3, 2, 5, 7), b[:, :, :, 70]


def bearing(z, i):
    x = z["x"][i, 1]
    dx = x[:, K, :2] - x[:, V, :2]
    angle = (np.rad2deg(np.arctan2(dx[:, :, 1], dx[:, :, 0])) - x[:, V, 3] + 180) % 360 - 180
    valid = (np.abs(angle) >= 20) & (np.abs(angle) <= 150)
    return (np.sign(angle) * valid).reshape(-1, 10, 5)


def groups(z, i):
    n = len(i)
    live = z["live"][i]
    view = z["geom"][i, 1][:, V, K, 3].reshape(n, 10, 5).any(2)
    blocked = z["geom"][i, 1][:, V, K, 2].reshape(n, 10, 5).any(2)
    blind = z["x"][i, 1, :, 14] > 0
    active = z["history"][i][:, :, :, [0, 2, 3]].any((2, 3))
    bits = z["packet"][i].any(2)
    sign = (bits[:, :, :, 1] | bits[:, :, :, 3]) & (bits.sum(3) == 1)
    cue = sign.any(2)
    return {
        name: mask & live
        for name, mask in dict(
            all=live,
            step=sign[:, :, 0],
            gun=sign[:, :, 1],
            lateral=cue,
            hidden=cue & ~view & ~active,
            still=~view & ~active,
            visible=view,
            smoke=blocked,
            flashed=blind,
            hero=np.arange(10) == z["i"][i, None],
            crowd=(live.reshape(n, 2, 5).sum(2).min(1) >= 3)[:, None],
        ).items()
    }


def tasks(z, i, p):
    a, b, c = split(p)
    late = b.sum(2)
    aim = bearing(z, i)
    mask = aim[:, :, None, :] == np.array([-1, 99, 1])[None, None, :, None]
    toward = (b * mask[:, :, :, None, :, None]).sum(2)
    both = late + a
    return dict(
        late=late,
        early=a,
        any=both,
        joint=p,
        turn=b.sum((3, 4, 5)) + c,
        turn_hit=b,
        direction=late.sum((3, 4)),
        opponent=late.sum((2, 4)),
        toward=toward.sum(4),
        attack=late[:, :, 0].sum(3),
        exposed=late[:, :, 1].sum(3),
        convert=late[:, :, :, :, 2:].sum(4),
        safe=late[:, :, :, :, 4],
        trade=late[:, :, :, :, 6],
        trade_any=both[:, :, :, :, 6],
        timing=np.stack([a.sum((2, 3, 4)), late.sum((2, 3, 4))], 2),
    )


def scores(z, i, p, y):
    def cat(a, b):
        diff = (a - b).reshape(len(i), 10, -1).astype(float)
        return (diff**2).sum(2) + diff.sum(2) ** 2

    return {k: cat(v, y[k]) for k, v in tasks(z, i, p).items()}


def evaluate(rows, z, t, d, s, keys, reader=read):
    pool = {}
    for key in keys:
        i, p, w = reader(z, s, key)
        if not pool:
            h = truth(z, t, i)
            y = tasks(z, i, np.eye(283, dtype="f")[h])
        pool[key] = scores(z, i, p, y)
    for scope, live in groups(z, i).items():
        if s != "strict" and scope not in ("all", "hidden", "lateral"):
            continue
        g = np.flatnonzero(live.any(1))
        if len(g) < 20:
            continue
        stat = bootstrap(d, z["r"][i[g]])
        weight = live[g] / live[g].sum(1)[:, None]
        for k, ref in [(keys[0], r) for r in keys[1:]]:
            for task, a in pool[ref].items():
                if scope != "all" and task not in ("late", "turn", "turn_hit", "toward"):
                    continue
                if ref == "direct" and task in ("turn", "joint", "turn_hit", "toward"):
                    continue
                b = pool[k][task]
                u = (a[g] * weight).sum(1)
                v = (b[g] * weight).sum(1)
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task=task,
                        model=k,
                        ref=ref,
                        n=len(g),
                        players=live.sum(),
                        base=u.mean(),
                        score=v.mean(),
                        **stat(u - v),
                    )
                )


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        evaluate(rows, z, t, d, s, MAIN + (TEST if s == "strict" else ()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "yarrowscore.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and task=='late'").to_string(index=False))


if __name__ == "__main__":
    main()
