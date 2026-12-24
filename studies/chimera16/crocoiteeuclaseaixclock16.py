"""Scheduled development reads. First sampled displacement before death or round end."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixburst16 import OUT, compare, data, fit, folds, rounds
from crocoiteeuclaseaixfit16 import read, store, weave


def prepare():
    b, d, src, n, f = data()
    a = read("data", weave)
    z = read("field", store)
    size = len(src)
    x = a["x"][:size]
    live = f["live"]
    np.testing.assert_array_equal(live, x[:, -1, :, 0] > 0)
    np.testing.assert_array_equal(n["tick"], a["tick"][:size])
    speed = np.linalg.norm(np.diff(x[:, :, :, 2:5], axis=1), axis=3)
    i, u = np.where(live & (speed[:, 1:].sum(1) <= 5))
    r = n["r"][i]
    ticks = np.arange(4, 65, 4)
    moved = np.zeros((len(i), len(ticks)), bool)
    end = np.full(len(i), -1)
    for rid, start, _, frames, _ in rounds(d):
        h = np.flatnonzero(r == rid)
        now = n["tick"][i[h]] - start
        end[h] = len(frames) - 1 - now
        np.testing.assert_allclose(frames[now, u[h], :8], x[i[h], -1, u[h], :8], atol=1e-4)
        future = now[:, None] + ticks
        row, col = np.where(future < len(frames))
        j = h[row]
        frame = frames[future[row, col], u[j]]
        moved[j, col] = (frame[:, 0] > 0) & (np.linalg.norm(frame[:, 2:5] - x[i[j], -1, u[j], 2:5], axis=1) >= 20)
    assert (end >= 0).all()
    death = f["delay"][i, u]
    first = np.where(moved.any(1), ticks[moved.argmax(1)], 9999)
    move = (first <= 64) & (first < death)
    dead = ~move & (death <= 64) & (death <= end)
    ended = ~move & ~dead & (end < 64)
    targets = dict(move=move, dead=dead, end=ended)
    print(
        "reads rounds move death end still",
        len(i),
        len(np.unique(r)),
        move.sum(),
        dead.sum(),
        ended.sum(),
        sum(~(move | dead | ended)),
    )
    pair = a["i"] < size
    key = a["i"][pair] * 10 + a["u"][pair]

    def pool(v):
        out = np.zeros((size * 10, v.shape[1]))
        np.maximum.at(out, key, v[pair])
        return out[i * 10 + u]

    base = np.c_[
        n["age"][i] / 640,
        u // 5,
        live.reshape(-1, 2, 5).sum(2)[i],
        x[i, -1, u, 0] / 100,
        x[i, -1, u, 1],
        x[i, -1, u, 7],
        a["flash0"][i, u].clip(0, 1),
        pool(z["base"][:, 1:3]),
        pool(z["vision"][:, :8]),
    ]
    motion = np.c_[speed[i, :, u] / 40, pool(z["move"][:, 3:7])]
    core = np.c_[base, motion]
    own = a["cues"][i, :, u].any(1)
    state = np.c_[core, own]
    damage = np.c_[x[i, 0, u, 0] - x[i, 1, u, 0], x[i, 1, u, 0] - x[i, -1, u, 0]] / 100
    return b, d, src, n, i, u, r, state, damage, targets, first, death, pool, z


def main():
    b, d, src, n, i, u, r, state, damage, targets, first, death, pool, z = prepare()
    gun = pool(z["gun"])
    foot = pool(z["foot"])
    designs = dict(
        state=state,
        gun=np.c_[state, gun],
        steps=np.c_[state, foot],
        both=np.c_[state, gun, foot],
        wrong=np.c_[state, pool(z["fakegun"]), pool(z["fakefoot"])],
        older=np.c_[state, pool(z["older"])],
        recent=np.c_[state, pool(z["recent"])],
    )
    # Separate the earlier and later halves of the history and account for recent health loss.
    past = pool(z["older"])
    fresh = pool(z["recent"])
    designs.update(
        hp=np.c_[state, damage],
        earlyhp=np.c_[state, damage, past],
        latehp=np.c_[state, damage, fresh],
        split=np.c_[state, damage, past, fresh],
    )
    rows = []
    for k, tr, te in folds(b, src):
        assert not tr[te[i], i].any()
        w = tr[:, i].astype("f") / np.bincount(r)[r].astype("f")
        vals = {}
        for tag, design in designs.items():
            vals[tag] = np.stack([(fit(design, y, w, te[i]) - y) ** 2 for y in targets.values()], 1)
        for scope, take in dict(all=i >= 0, quiet=gun[:, 0] == 0, fire=gun[:, 0] > 0).items():
            print(k, scope, take.sum(), [int(y[take].sum()) for y in targets.values()])
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                k[:-1],
                vals,
                [
                    ("both", "state"),
                    ("both", "wrong"),
                    ("both", "gun"),
                    ("both", "steps"),
                    ("recent", "older"),
                    ("older", "state"),
                    ("earlyhp", "hp"),
                    ("latehp", "hp"),
                    ("split", "hp"),
                    ("split", "earlyhp"),
                ],
                list(targets),
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
