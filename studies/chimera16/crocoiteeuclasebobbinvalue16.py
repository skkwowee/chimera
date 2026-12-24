"""Round prediction from equal-role controls, direct movement and tactical probability changes."""

import numpy as np
from crocoiteeuclasebobbinpredict16 import data, expit, fit, folds, read, store, tasks
from crocoiteeuclasekeelroute16 import build


def design(o, t, f):
    i = t["i"]
    j = t["j"]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    base = build(o["live"], o["age"], o["x"][:, -1].astype(float), o["gear"], o["kit"], o["path"])
    yield "route", base

    def peak(x, mask):
        return np.maximum.reduceat(x * mask[:, None], start, axis=0)

    sign = np.where(o["v"] >= 5, 1.0, -1.0)
    space = np.c_[
        base, sign, sign * peak(f["space"][:, [14]], t["ally"])[:, 0], o["before"][np.arange(len(i[start])), o["v"]]
    ]
    yield "space", space
    for name, tag in [("motion", "motion"), ("prior", "prior"), ("wrong", "wrong")]:
        speed = f[tag][:, [0, 2, 3]]
        x = np.c_[space, peak(speed, j < 5), peak(speed, j >= 5)]
        yield name, x
    for tag in ["now", "old", "swap"]:
        z = f[tag]
        pressure = peak(z[:, [3, 4]], t["ally"]) * sign[:, None]
        net = peak(z[:, [1, 2]], j < 5) - peak(z[:, [1, 2]], j >= 5)
        yield tag, np.c_[space, pressure, net]


def main():
    b, *_ = data()
    o = read("data", store)
    t = read("task", store)
    f = read("field", store)
    q = read("predict", store)
    r = o["r"]
    i, j = t["i"], t["j"]
    sign = np.where(o["v"] >= 5, 1.0, -1.0)
    y = o["win"]
    out = {}

    def total(z):
        return np.bincount(i, weights=z, minlength=len(r))

    def summarize(task, z):
        if task == "reply":
            return total(z * t["ally"]).clip(0, 1) * -sign
        if task == "advance":
            return total(z * (j >= 5))
        return total(z * np.where(j >= 5, 1.0, -1.0))

    truth = {name: summarize(name, target.astype(float)) for name, target, _ in tasks(t)}
    assert (total((t["reply"] <= 96) * 1.0) <= 1).all()
    xs = dict(design(o, t, f))
    for k, tr, te in folds(b, o["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        for tag, x in xs.items():
            coef = fit(x, y, w, 3)[te]
            out[k + tag] = expit(coef[:, 0] + (x * coef[:, 1:]).sum(1))
        base = xs["space"]
        for name, ids in dict(
            reply=["reply"],
            advance=["advance"],
            death=["death"],
            sent=["sent"],
            together=["advance", "sent", "death", "reply"],
        ).items():
            x = np.column_stack([base] + [truth[key] for key in ids])
            coef = fit(x, y, w, 3)[te]
            off = coef[:, 0] + (base * coef[:, 1 : 1 + base.shape[1]]).sum(1)
            slope = coef[:, -len(ids) :]

            def value(z, slope=slope, off=off, name=name):
                if name == "reply":
                    p = abs(z[:, 0])
                    return p * expit(off - sign * slope[:, 0]) + (1 - p) * expit(off)
                return expit(off + (z * slope).sum(1))

            for tag in ["space", "motion", "prior", "wrong", "risk", "now", "old", "swap", "cue", "other", "history"]:
                z = np.column_stack([summarize(key, q[k + tag + key]) for key in ids])
                out[k + name + tag] = value(z)
        print(k, flush=True)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()
