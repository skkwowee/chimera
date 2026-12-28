"""At kill +16 ticks, predict the trader and their survival without knowing the next kill. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldavenge16 import OUT, compare, fit, labels, rotate
from worldavengesurvival16 import targets
from worldcoversight16 import refresh
from worldcoverturn16 import follow
from worldrefresh16 import main as run


def study(
    split,
    meta,
    g,
    mask,
    w,
    fold,
    clocks,
    h,
    row,
    p,
    q,
    actor,
    dead,
    after,
    current,
    role,
    designs,
    second,
    lookup,
    tick,
    delta,
    delay,
    trade,
    y,
    context,
    *args,
    cache,
    rows,
    calls,
    extension=None,
):
    if not cache:
        now = follow(clocks, tick, actor, dead, current)
        valid = ((now[:, :, 5] > 0) == after).all(1) & ~now[:, :, 13].any(1)
        keep = valid[row]
        u, s, v = row[keep], p[keep], q[keep]
        who, lead = labels(tick, np.unique(u), actor)
        assert (lead[who >= 0] > 0.25).all()
        down, _ = targets(tick, who, lead)
        old = refresh(u, s, v, tick, current, after, offset=0)[0]
        new = refresh(u, s, v, tick, now, after)[0]
        cache["inputs"] = now, u, s, v, who, lead, down, old, new
    now, u, s, v, who, lead, down, old, new = cache["inputs"]
    edge = np.flatnonzero(v == actor[u])
    k = u[edge]
    a = s[edge]
    b = v[edge]
    idx, group = np.unique(k, return_inverse=True)
    use = mask & np.isin(np.arange(len(g)), idx)
    for f in np.unique(fold[use]):
        assert not np.isin(g[use & (fold == f)], g[w[f] > 0]).any()
    event = who >= 0
    truth = who[k] == a
    sw = rotate(k)

    def pool(val):
        return np.bincount(k, val, minlength=len(g))

    np.testing.assert_array_equal(pool(truth), event)

    def geometry(pos, angles, i, j):
        gap = pos[k, j, :3] - pos[k, i, :3]
        gap[:, 2] -= 19
        dist = np.linalg.norm(gap, axis=1).clip(1)
        yaw, pitch = np.deg2rad(angles[k, i, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        return np.exp(-dist / 650), np.exp(-np.rad2deg(np.arccos(((gap * view).sum(1) / dist).clip(-1, 1))) / 15)

    def features(pos, angles, hp, access, hurt):
        near, aim = geometry(pos, angles, a, b)
        rev = geometry(pos, angles, b, a)[1]
        line = access["flash"][edge][:, [0, 2]]
        return np.c_[
            np.ones(len(k)),
            pool(np.ones(len(k)))[k],
            hp[k, a, 5] / 100,
            hp[k, b, 5] / 100,
            near,
            aim,
            rev,
            line,
            line[:, 0] * aim,
            line[:, 1] * rev,
            hurt["hit"][edge],
        ]

    def predict(mat):
        co = fit(mat, truth, group, w[:, idx], True, pen=30)
        rate = np.exp((mat * co[fold[k]]).sum(1))
        return rate / (1 + pool(rate)[k])

    # Other surviving opponents could kill a candidate after they trade.
    others = (s != actor[u]) & (v // 5 != actor[u] // 5)

    def conditional(state, data):
        def incoming(val):
            return np.bincount(10 * u[others] + v[others], val[others], minlength=10 * len(g))[10 * k + a]

        mat = np.c_[
            np.ones(len(k)),
            state[k, a, 5] / 100,
            incoming(np.ones(len(u))),
            incoming(data["flash"][:, 0]),
            incoming(data["flash"][:, 1]),
        ]
        obs = np.flatnonzero(truth)
        co = fit(mat[obs], down[k[obs]], np.arange(len(obs)), w[:, k[obs]], True, pen=30)
        return expit((mat * co[fold[k]]).sum(1))

    risk = conditional(now, new)
    prior = conditional(current, old)
    side = np.where(actor < 5, 1.0, -1.0)
    ctx = np.c_[
        context,
        side,
        after.reshape(len(g), 2, 5).sum(2),
        now[:, :, 5].reshape(len(g), 2, 5).sum(2) / 100,
        now[np.arange(len(g)), actor, 5] / 100,
    ]

    def value(mat, pen=30):
        return fit(mat[idx], y[idx] * 0.998 + 0.001, np.arange(len(idx)), w[:, idx], True, pen=pen)[fold]

    co = value(np.c_[ctx, side * event, side * down])
    raw = (ctx * co[:, :-2]).sum(1)
    quiet = expit(raw)
    traded = expit(raw + side * co[:, -2])
    lost = expit(raw + side * co[:, -2:].sum(1))
    values = {"direct": ((expit((ctx * value(ctx)).sum(1)) - y) ** 2)[:, None]}
    scores = {}
    full = predict(features(now, now, now, new, new))
    for name, prob, r in [
        ("fresh", full, risk),
        ("initial", predict(features(current, current, current, old, old)), prior),
        ("oldAim", predict(features(now, current, now, new, new)), risk),
        ("oldPos", predict(features(current, now, now, new, new)), risk),
        ("oldAccess", predict(features(now, now, now, old, new)), risk),
        ("oldDamage", predict(features(now, now, now, new, old)), risk),
        ("oldRisk", full, prior),
        ("swap", full[sw], risk),
    ]:
        mass = pool(prob)
        joint = pool(prob * r)
        assert (mass <= 1).all() and (joint <= mass).all()
        scores[name] = np.c_[(mass - event) ** 2, pool((prob - truth) ** 2) + (mass - event) ** 2, (joint - down) ** 2]
        values[name] = ((quiet + mass * (traded - quiet) + joint * (lost - traded) - y) ** 2)[:, None]
        matrix = np.zeros((len(g), 10))
        matrix[k, a] = prob
        for cutoff in [0, 0.2, 0.4, 0.6]:
            call = use & (matrix.max(1) >= cutoff)
            ok = call & (matrix.argmax(1) == who)
            calls.append(
                dict(
                    split=split,
                    model=name,
                    threshold=cutoff,
                    initial=mask.sum(),
                    eligible=use.sum(),
                    events=(use & event).sum(),
                    deaths=(use & down).sum(),
                    pred_deaths=joint[use].sum(),
                    calls=call.sum(),
                    correct=ok.sum(),
                    false=(call & ~ok).sum(),
                    expected=matrix.max(1)[call].sum(),
                    half=(ok & (lead >= 0.75)).sum(),
                    second=(ok & (lead >= 1.25)).sum(),
                )
            )
    tests = [("fresh", key) for key in scores if key != "fresh"]
    compare(rows, meta, g, use, 16, "response", split, scores, tests, ["trade", "player", "death"])
    compare(rows, meta, g, use, 16, "value", split, values, tests + [("fresh", "direct")], ["winner"])
    if extension is not None:
        extension(
            rows,
            split,
            meta,
            g,
            use,
            k,
            sw,
            truth,
            down,
            ctx,
            side,
            pool,
            full,
            risk,
            value,
            y,
            values,
            features(now, now, now, new, new),
        )
    print(calls[-1], flush=True)


if __name__ == "__main__":
    rows = []
    calls = []
    run(partial(study, cache={}, rows=rows, calls=calls), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeadvance16_{key}.csv", index=False, float_format="%.10f")
