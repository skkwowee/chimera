"""Ruby. Competing forecasts after a unique equalizer. Primary strict
three-way summed Brier for the former leader regaining first,
the equalizing side going ahead first or neither, through +128 ticks.
All eligible pauses weighted equally. Lead at two and eight seconds
in this study requires that same side to have broken the tie first.
The eight-second label is evaluated only as a joint prediction of
the initial change and later outcome. Whole-series bootstrap with
fixed development predictions. Transfer panels overlap.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development, first
from rubynet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
        np.testing.assert_array_equal(f["kills"], z["kills"][i])
        pred = f["pred"]
    return i, pred[:, :721], pred[:, -1]


def panels(z, t, i):
    a = np.arange(len(i))
    g = a[t["even"][i]]
    m = z["live"][i].reshape(-1, 2, 5).sum(2)
    f = first(z["r"][i[g]], z["tick"][i[g]], -g)
    return dict(
        even=g, first=g[f], crowd=g[m[g, 0] >= 3], duo=g[m[g, 0] <= 2], post=g[z["plant"][i[g]].astype(bool)], all=a
    )


def unpack(q):
    return q[:, :720].reshape(-1, 3, 10, 6, 4)


def sides(p):
    return p.reshape(-1, 3, 2, 5, 6, 4).sum((1, 3, 4, 5))[:, ::-1]


def names(p):
    return p[:, :, :, :5].reshape(-1, 3, 2, 5, 5, 4).sum((1, 3, 5))[:, ::-1].reshape(-1, 10)


def values(z, i, p):
    a = np.arange(len(i))
    h = z["i"][i] // 5

    def former(q):
        return sides(q)[a, 1 - h]

    def finish(where):
        return p.reshape(-1, 3, 2, 5, 6, 4)[a, :, h][:, :, :, :, where].sum((1, 2, 3, 4))

    late = p[:, 2].reshape(-1, 2, 5, 6, 4)[a, h].sum((1, 2, 3))
    return dict(
        regain=former(p),
        swing=sides(p)[a, h],
        late=late,
        hold=finish([2, 3]),
        lasting=finish([1, 3]),
        both=finish([3]),
        traded=p[a, :, z["i"][i], :5].sum((1, 2, 3)),
    )


def truth(z, t, i):
    h = z["i"][i] // 5
    victim = t["victim"][i]
    valid = t["valid"][i]
    regain = valid & (victim // 5 == h)
    end = t["end"][i]
    return dict(
        regain=regain,
        swing=valid & ~regain,
        late=regain & (t["lag"][i] > 64),
        hold=regain & (end >= 2),
        lasting=regain & (end % 2 == 1),
        both=regain & (end == 3),
        traded=(victim == z["i"][i]) & (t["source"][i] < 10),
    )


def rate(z, t, i, q, w):
    p = unpack(q)
    victim = t["victim"][i]
    source = t["source"][i]

    def cat(a, y):
        return (a * a).sum(1) + 1 - 2 * a[np.arange(len(a)), y]

    def joint(a, y):
        return cat(np.c_[a, 1 - a.sum(1)], y)

    own = np.where(victim < 10, 1 - victim // 5, 2)
    named = p[:, :, :, :5].sum((1, 4))
    role = np.where(source < 10, victim * 5 + source % 5, 50)
    labels = truth(z, t, i)
    out = {k: (v - labels[k]) ** 2 for k, v in values(z, i, p).items()}
    out.update(
        side=joint(sides(p), own),
        full=cat(q, t["code"][i, 0]),
        time=joint(p.sum((2, 3, 4)), t["phase"][i]),
        victim=joint(p.sum((1, 3, 4)), victim),
        shooter=joint(names(p), source),
        pair=joint(named.reshape(-1, 50), role),
        ending=joint(p.sum((1, 2, 3)), t["end"][i]),
        win=(w - z["frame"].win.to_numpy(float)[i]) ** 2,
    )
    return out


def equal(z, i, q):
    p = unpack(q).reshape(-1, 3, 2, 5, 6, 4)
    live = z["live"][i].reshape(-1, 2, 5)
    w = live / live.sum(2, keepdims=True)
    projected = p.sum(3, keepdims=True) * w[:, None, :, :, None, None]
    projected[..., :5, :] = projected[..., :5, :].sum(4, keepdims=True) * w[:, None, ::-1, None, :, None]
    r = np.c_[projected.reshape(-1, 720), q[:, 720]]
    np.testing.assert_allclose(sides(p), sides(unpack(r)), atol=2.0e-6)
    return r


def compare(z, d, t, i, s, pool, cases, rows):
    for scope, g in panels(z, t, i).items():
        if len(g) < 20:
            continue
        stat = bootstrap(d, z["r"][i[g]])
        for model, ref in cases:
            for task, vals in pool[model].items():
                if scope != "even" and task not in ("side", "regain", "late", "pair", "win", "full"):
                    continue
                if ref == "equal" and task not in ("full", "victim", "pair", "shooter"):
                    continue
                if scope == "all" and task in ("regain", "late"):
                    continue
                a = pool[ref][task][g]
                b = vals[g]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=ref,
                        model=model,
                        task=task,
                        n=len(g),
                        base=a.mean(),
                        score=b.mean(),
                        **stat(a - b),
                    )
                )
                if scope == "even" and task == "side":
                    print(s, model, ref, a.mean(), b.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, w = read(z, s, key)
            pool[key] = rate(z, t, i, q, w)
            if key == "race":
                pool["equal"] = rate(z, t, i, equal(z, i, q), w)
        compare(z, d, t, i, s, pool, [("race", k) for k in keys[1:] + ("equal",)], rows)
    pd.DataFrame(rows).to_csv(OUT / "rubyscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
