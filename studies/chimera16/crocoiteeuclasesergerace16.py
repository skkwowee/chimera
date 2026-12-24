"""Which CT attempts, if any, given projected approach and geometry around the bomb?"""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasesergefit16 import data, folds, read, spool, store, voile
from crocoiteeuclasevoilerace16 import fit


def options(o, ix, p, h, j):
    i = ix[h]
    live = o["live"][ix]
    alt = rotate(live)
    x = o["x"].astype(float)
    gap = o["bomb"][i] - x[i, -1, j, 2:5]
    dist = np.linalg.norm(gap, axis=1)
    path = o["path"][i, -1, j]
    kit = o["kit"][i, j]
    age = o["age"][i] / 64
    slack = 41 - age - np.maximum(0, path - 60) / 230 - np.where(kit, 5, 10)
    base = np.c_[
        live[h].reshape(-1, 2, 5).sum(2),
        age / 41,
        kit,
        slack.clip(-8, 10) / 10,
        x[i, -1, j, 0] / 100,
        o["gear"][i, j],
        np.exp(-dist / 200),
        np.exp(-path / 500),
        dist <= 65,
    ]
    yield "base", base

    def motion(a, end):
        v = (x[i, end, a, 2:5] - x[i, end - 1, a, 2:5]) * 8
        return np.c_[np.linalg.norm(v, axis=1) / 250, (v * gap).sum(1) / dist.clip(1) / 250]

    moving = np.c_[base, motion(j, -1)]
    yield "moving", moving
    yield "other", np.c_[base, motion(alt[h, j], -1)]
    yield "exposed", np.c_[moving, p["clear"][h, :, j].mean(1), p["clear"][h, :, :5].any(2).mean(1)]
    for name in ["current", "old", "swap"]:
        aims = p[name]
        own = aims[h, :, j].max(1)
        danger = aims[h, :, :5].max(2)
        yield name, np.c_[moving, own]
        yield name + "hold", np.c_[moving, own, danger.max(1), danger.min(1)]
    yield "cue", np.c_[moving, p["current"][h, :, j].max(1), o["cue"][i, :, j].any(1)]


def main():
    b, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    p = read("bomb", store)
    t = read("tap", store)
    h, j = np.where(o["live"][ix] & (np.arange(10) >= 5))
    y = (
        np.c_[t["dt"][h] <= 256, (t["dt"][h] <= 256) & (t["dt"][h] < t["first"][h]), t["dt"][h] < 9999]
        & (j == t["slot"][h])[:, None]
    )
    out = dict(h=h, j=j, y=y)
    print(y[o["core"][ix[h]]].sum(0), flush=True)
    for name, x in options(o, ix, p, h, j):
        for k, tr, te in folds(b, o["src"][ix]):
            out[k + name] = np.column_stack([fit(x, a, h, o["r"][ix], tr, te) for a in y.T])
        print(name, flush=True)
    np.savez(store("race"), **out)


if __name__ == "__main__":
    main()
