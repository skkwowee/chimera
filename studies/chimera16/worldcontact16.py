"""Opening-tick response forecasts with nine survivors. Development only."""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapliveview16 import flash_estimate
from worldreply16 import OUT, I, J, compare, data, forecast, price, read


def inputs():
    meta, g, folds, idx, role, y, models, ctx, win = data()
    z = read()
    with (
        np.load(OUT / "islegrid-local.npz") as f,
        np.load(OUT / "deltarole-local.npz") as t,
        np.load(OUT / "fordrole-local.npz") as q,
    ):
        use = z["live"].all(1) & (f["delay"][:, 0] <= 192)
        j = pd.Index(t["r"]).get_indexer(z["r"][use])
        assert (j >= 0).all() and not t["miss"][j].any()
        np.testing.assert_array_equal(t["r"], q["r"])
        np.testing.assert_array_equal(t["tick"][j], f["tick"][use] + f["delay"][use, 0])
        delay = f["delay"][use]
        first = f["pos"][use, 0]
        np.testing.assert_array_equal(t["s"][j], I[first])
        np.testing.assert_array_equal(t["v"][j], J[first])
        keep = (t["x"][j, -1, :, 5] > 0).sum(1) == 9
        j = j[keep]
        x = t["x"][j]
        cues = t["cues"][j]
        line = q["current"][j]
        smoke = t["smoke"][j]
        b = t["v"][j]
    n = len(j)
    i, k = np.where((b[:, None] != I) & (b[:, None] != J))
    s, v = I[k], J[k]
    now = x[:, -1]
    assert ((now[i, s, 5] > 0) & (now[i, v, 5] > 0)).all()
    pick = keep[idx]
    roles = role[pick]
    np.testing.assert_array_equal(roles[:, 2], v == I[first][keep][i])
    groups = {key: (a[:, keep], b[:, keep]) for key, (a, b) in folds.items()}
    flash = flash_estimate(x[..., 14], np.array([128, 64, 32, 16, 8, 1, 0]))[:, -1].clip(0, 1)

    def both(a):
        return np.c_[a[i, s], a[i, v]]

    def angles(h):
        a = degrees(x[:, h])
        return np.stack([a[i, s, v], a[i, v, s]], 1)

    gap = now[i, v, :3] - now[i, s, :3]
    dist = np.linalg.norm(gap, axis=1)
    near = np.exp(-dist / 700)
    velocity = (now[:, :, :3] - x[:, 3, :, :3]) / 60
    step = (velocity[i, s] * gap).sum(1) / dist.clip(1)
    speed = both(np.linalg.norm(velocity, axis=2))
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    space = np.c_[
        models["role"][pick],
        near,
        near**2,
        both(now[:, :, 5] / 100),
        both(now[:, :, 7] / 4500),
        both(ready),
        both(flash),
        line[i, s, v],
        line[i, v, s],
        smoke[i, s, v],
    ]
    move = np.c_[space, speed, step]

    def facing(h):
        a = angles(h)
        return np.c_[np.exp(-a / 18), np.exp(-a / 4)]

    aim = facing(-1)
    latest = np.c_[move, aim]
    swap = aim.copy()
    ids = np.flatnonzero(roles[:, 2]).reshape(n, 4)
    swap[ids] = aim[np.roll(ids, 1, axis=1)]
    recent = both(cues[:, 1].clip(0, 2))
    earlier = both(cues[:, 0].clip(0, 2))
    hist = np.c_[latest, facing(3), facing(2)]
    bank = dict(
        prior=models["aim"][pick],
        space=space,
        move=move,
        aim=latest,
        swap=np.c_[move, swap],
        stale=np.c_[move, facing(2)],
        history=hist,
        cue=np.c_[hist, recent],
        oldcue=np.c_[hist, earlier],
    )
    peer = np.tile(np.arange(10), (n, 1))
    for h, (killer, dead) in enumerate(zip(I[first][keep], b, strict=True)):
        for team in (0, 5):
            others = np.setdiff1d(np.arange(team, team + 5), [killer, dead])
            assert len(others) == 4
            peer[h, others] = np.roll(others, 1)
    swapped = both(cues[np.arange(n)[:, None], 1, peer].clip(0, 2))
    bank.update(
        shuffle=np.c_[hist, swapped],
        nofire=np.c_[hist, recent[:, [1, 2, 3, 5, 6, 7]]],
        nostep=np.c_[hist, recent[:, [0, 2, 3, 4, 6, 7]]],
        nohit=np.c_[hist, recent[:, [0, 1, 4, 5]]],
    )
    lag = delay[keep, 2] - delay[keep, 0]
    sign = ctx[keep, 1:2]
    health = now[:, :, 5] / 100
    state = np.c_[ctx[keep], health[:, :5].sum(1) - health[:, 5:].sum(1)]
    for mask in [roles[:, 2], roles[:, 0]]:
        pool = np.c_[near, aim[:, :2], line[i, s, v]].reshape(n, 40, -1)
        state = np.c_[state, sign * (pool * mask.reshape(n, 40, 1)).max(1)]
    return meta, g[keep], groups, i, roles, y[pick], bank, state, win[keep], near, lag


def main():
    meta, g, folds, i, role, y, models, ctx, win, near, lag = inputs()
    rows = []
    summary = []

    def agg(p):
        return (role * p[:, None]).reshape(len(g), 40, 4).sum(1)

    def traders(p):
        return p[role[:, 2]].reshape(len(g), 4)

    truth = traders(y)
    hit = truth.any(1)
    print(len(g), hit.sum(), flush=True)
    for split, (tr, test) in folds.items():
        use = test.any(0)
        direct, base, change = price(ctx, win, tr, test, agg(y))
        values = {"direct": ((direct - win) ** 2)[:, None]}
        scores = {}
        ranks = dict(near=traders(near))
        for key, x in models.items():
            p = forecast(x, y, i, tr, test)
            ranks[key] = traders(p)
            d = (p - y).reshape(len(g), 40)
            scores[key] = np.c_[
                (d * d).sum(1) + d.sum(1) ** 2, (agg(p) - agg(y)) ** 2, ((traders(p) - truth) ** 2).sum(1)
            ]
            values[key] = ((base + (change * agg(p)).sum(1) - win) ** 2)[:, None]
            if key in ["aim", "prior", "cue"]:
                total = traders(p).sum(1)
                for threshold in [0, 0.2, 0.3, 0.4, 0.5]:
                    show = use & (total >= threshold)
                    summary.append(
                        dict(
                            lead32=(hit[show] & (lag[show] >= 32)).sum(),
                            lead64=(hit[show] & (lag[show] >= 64)).sum(),
                            correct_name=((traders(p)[show].argmax(1) == truth[show].argmax(1)) & hit[show]).sum(),
                            split=split,
                            model=key,
                            threshold=threshold,
                            shown=show.sum(),
                            expected=total[show].sum(),
                            actual=hit[show].sum(),
                            eligible=use.sum(),
                            trades=hit[use].sum(),
                        )
                    )
        tests = (
            [("aim", j) for j in ("prior", "move", "swap", "stale")]
            + [("move", "space"), ("history", "aim"), ("cue", "history"), ("cue", "oldcue")]
            + [("cue", j) for j in ("shuffle", "nofire", "nostep", "nohit")]
        )

        def score(m, table, tests, names, split=split):
            compare(rows, meta, g, m, 128, "opening", split, table, tests, names)

        score(use, scores, tests, ["race", "repeat", "teammate", "trade", "other", "trader"])
        score(use, values, tests + [("aim", "direct"), ("cue", "direct")], ["win"])
        errs = {}
        for key, a in ranks.items():
            top = a == a.max(1, keepdims=True)
            errs[key] = (1 - (top * truth).sum(1) / top.sum(1))[:, None]
        score(use & hit, errs, tests + [("aim", "near")], ["top1_error"])
        print(split, flush=True)
    for key, items in [("scores", rows), ("alerts", summary)]:
        pd.DataFrame(items).to_csv(OUT / f"worldcontact16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
