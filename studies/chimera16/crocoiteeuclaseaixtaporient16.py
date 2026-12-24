"""Forecast a near-bomb CT's turn toward a frozen attacker bearing."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapbrake16 import OUT, compare, folds, grid, prepare
from fuseclock16 import rounds


def angle(p, bearing):
    yaw, pitch = np.deg2rad(p[..., 5]), np.deg2rad(p[..., 6])
    view = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
    return np.rad2deg(np.arccos((view * bearing).sum(-1).clip(-1, 1)))


def features(d, o, z, mate, extra=None):
    x = o["x"]
    u = o["u"]
    j = np.arange(len(u))
    events = np.zeros((len(u), 32, 5, 2), bool)
    future = np.zeros((len(u), 32, 8), "f")
    found = np.zeros(len(u), bool)
    for r, start, _, frames, e in rounds(d):
        ix = np.flatnonzero(o["r"] == r)
        if not len(ix):
            continue
        t = o["tick"][ix] - start
        np.testing.assert_allclose(frames[t], x[ix, -1])
        events[ix] = e[t[:, None] + np.arange(-31, 1), :5][:, :, :, [4, 6]]
        times = t[:, None] + np.arange(1, 33)
        a, b = np.where(times < len(frames))
        future[ix[a], b] = frames[times[a, b], u[ix[a]]]
        found[ix] = True
    assert found.all()
    live = x[:, -1, :5, 0] > 0
    h, v = np.where(live)
    ct = x[j, :, u][h]
    enemy = x[h, -1, v]
    vec = enemy[:, 2:5] - ct[:, -1, 2:5]
    vec[:, 2] += -19 - 14 * enemy[:, 7] + 18 * ct[:, -1, 7]
    dist = np.linalg.norm(vec, axis=1)
    direction = vec / dist.clip(1)[:, None]
    now = angle(ct[:, -1], direction)
    prev = angle(ct[:, -9], direction)
    later = angle(future[h], direction[:, None])
    valid = future[h, :, 0] > 0
    turn = ((later <= now[:, None] - 20) & valid).any(1)
    lock = ((later <= 15) & valid).any(1)
    damage = ct[:, -17, 0] > ct[:, -1, 0]
    speed = np.linalg.norm(enemy[:, 2:5] - x[h, -9, v, 2:5], axis=1)
    base = np.c_[z["path"][h], now / 90, (prev - now) / 45, np.log1p(dist), speed / 32, damage]
    wrong = v.copy()
    for delta in range(4, 0, -1):
        alt = (v + delta) % 5
        wrong = np.where(live[h, alt], alt, wrong)
    recent = events[h, 16:, v].any(1)
    old = events[h, :16, v].any(1)
    other = events[h, 16:, wrong].any(1)
    fresh = recent & ~old
    designs = dict(
        base=base,
        gun=np.c_[base, recent[:, 0]],
        step=np.c_[base, recent[:, 1]],
        recent=np.c_[base, recent],
        old=np.c_[base, old],
        wrong=np.c_[base, other],
        fresh=np.c_[base, fresh],
    )
    designs.update(
        swapped=np.c_[base, other & ~events[h, :16, wrong].any(1)],
        ended=np.c_[base, old & ~recent],
        newgun=np.c_[base, fresh[:, 0]],
        newstep=np.c_[base, fresh[:, 1]],
    )
    keep = now >= 35
    if extra is not None:
        return extra(d, o, h[keep], v[keep], {k: a[keep] for k, a in designs.items()}, np.c_[turn, lock][keep])
    return (
        h[keep],
        {k: a[keep] for k, a in designs.items()},
        np.c_[turn, lock][keep],
        dict(
            all=keep[keep],
            multi=(v != wrong)[keep],
            quiet=(~recent.any(1))[keep],
            new=fresh.any(1)[keep],
            no_damage=(~damage)[keep],
        ),
    )


def main():
    b, d, r, ids, lag, delay, y, features0, source = prepare(features)
    h, designs, target, groups = features0
    ix = ids[h]
    rr = r[ix]
    print([(k, m.sum(), target[m].sum(0)) for k, m in groups.items()])
    rows = []
    for k, tr, te in folds(b, source[ix]):
        assert not tr[te, np.arange(len(ix))].any()
        weights = tr / np.bincount(rr)[rr]
        errors = {}
        for name, x in designs.items():
            pen = np.full((len(tr), x.shape[1] + 1), 15.0)
            pen[:, :10] = 5
            p = np.stack(
                [grid(x, label * 0.998 + 0.001, weights, pen)[te, np.arange(len(ix))] for label in target.T], 1
            )
            errors[name] = (p - target) ** 2
        pairs = [("recent", tag) for tag in ["base", "old", "wrong"]] + [
            (tag, "base") for tag in ["gun", "step", "fresh"]
        ]
        pairs.extend([("fresh", tag) for tag in ["recent", "swapped", "ended", "newgun", "newstep"]])
        for scope, mask in groups.items():
            compare(rows, d, rr, mask, 0, scope, k[:-1], errors, pairs, ["turn20", "align15"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtaporient.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
