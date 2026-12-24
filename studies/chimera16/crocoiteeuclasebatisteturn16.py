"""Predict personal exposure changes, trades and deaths from as-of motion probes."""

import numpy as np
from crocoiteeuclasebatistefit16 import bob, data, designs, folds, predict, read, store
from crocoiteeuclaseloomlabel16 import events


def death_time(o, i, u):
    r, t, _, v, _, kind, _ = events()

    def key(r, p, t):
        return (r.astype(np.int64) * 10 + p) * 10**7 + t

    ok = (kind == 1) & (v >= 0) & (v < 10)
    bank = np.sort(key(r[ok], v[ok], t[ok]))
    now = key(o["r"][i], u, o["tick"][i])
    return np.minimum(np.r_[bank, 10**17][np.searchsorted(bank, now, "right")] - now, 9999)


def targets(o, t, g):
    mask = t["ally"]
    i, j, u = [t[k][mask] for k in ["i", "j", "u"]]
    death = death_time(o, i, u)
    own = t["death"][mask]
    np.testing.assert_array_equal(death_time(o, i, j).clip(max=129), own.clip(max=129))
    reply = t["reply"][mask]
    valid = g["alive"] & (g["steps"] < death[:, None]) & (g["steps"] < own[:, None])
    changed = (g["label"] != g["now"]) & valid
    dt = np.where(changed, g["steps"], 9999).min(1)
    return dict(
        flip32=dt <= 32,
        flip64=dt <= 64,
        early=reply <= 32,
        late=(reply > 32) & (reply <= 96),
        trade=reply <= 96,
        death=own <= 96,
        safe=(reply <= 96) & (own > 96),
    ), dt


def probes(o, t, f, g):
    m = t["ally"]
    i, j, u = [t[k][m] for k in ["i", "j", "u"]]
    ray = read("ray", bob)
    opts = dict(designs(f))
    fixed = np.c_[
        g["now"], ray["smoke0"][i, u, j], np.exp(-ray["angle0"][i, u, j] / 15), ray["flash0"][i, u].clip(0, 2)
    ]
    for tag in ["space", "move", "now", "cue"]:
        yield tag, np.c_[opts[tag][m], fixed]
    base = np.c_[opts["now"][m], fixed]
    for name in ["old", "wrong", "reverse", "drift"]:
        change = (g[name] != g["now"]).astype(float)
        yield name, np.c_[base, change[:, :2].mean(1), change[:, 2:].mean(1)]


def main():
    b, *_ = data()
    o, t, f = [read(k, bob) for k in ["data", "task", "field"]]
    g = read("ray", store)
    labels, dt = targets(o, t, g)
    i = t["i"][t["ally"]]
    r = o["r"][i]
    y = np.column_stack(list(labels.values()))
    out = dict(y=y, names=np.array(list(labels)), dt=dt)
    for clear in [False, True]:
        keep = (g["now"][:, 0] == clear) & o["core"][i]
        print(clear, keep.sum(), y[keep].sum(0), flush=True)
    for tag, x in probes(o, t, f, g):
        for k, tr, te in folds(b, o["src"][i]):
            out[k + tag] = np.column_stack([predict(x, a, r, tr, te, r >= 0, 10) for a in y.T])
        print(tag, flush=True)
    np.savez(store("turn"), **out)


if __name__ == "__main__":
    main()
