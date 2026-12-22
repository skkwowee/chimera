"""Quartz. Evaluate the next numerical setback and whether it lasts.
Primary on the leading team at 5v4 openings. For all other clocks
follow the killer's team relative to its current margin. Also score
the opposing side separately. Deadline eight seconds or round end.
Each clock has one weight. Resample series with development predictions
fixed. The refits overlap. All additional targets are exploratory.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, development, first
from quartznet16 import MAIN, OUT, SPLITS, TEST, load, path, targets


def read(z, s, key, loc=path):
    with np.load(loc(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        pred = f["pred"]
    return i, pred[:, :482].reshape(-1, 2, 241), pred[:, -1]


def panels(z, i):
    h = z["i"][i] // 5
    n = z["live"][i].reshape(-1, 2, 5).sum(2)
    a = np.arange(len(i))
    own, other = n[a, h], n[a, 1 - h]
    head = first(z["r"][i], z["tick"][i], -i)
    start = (own == 5) & (other == 4)
    lead = own == other + 1
    return dict(
        opening=head[start[head]],
        lead=a[lead],
        later=a[lead & ~start],
        all=a,
        even=a[own == other],
        post=a[z["plant"][i].astype(bool)],
        opposing=a,
    )


def side(z, i, flip=False):
    return np.arange(len(i)), z["i"][i] // 5 ^ int(flip)


def parts(z, t, i, q, flip=False):
    a, h = side(z, i, flip)
    u = q[a, h]
    y = {k: v[i, h] for k, v in t.items()}
    p = u[:, :240].reshape(-1, 5, 6, 2, 4)
    return u, p, y


def values(p):
    outcome = p.sum((1, 2, 3))
    return dict(
        drop=outcome.sum(1),
        late=p[:, :, :, 1].sum((1, 2, 3)),
        never=outcome[:, 0],
        temporary=outcome[:, 1],
        recover=outcome[:, 1:].sum(1),
        held=outcome[:, 2:].sum(1),
        payback=outcome[:, 2],
        down=outcome[:, :2].sum(1),
    )


def labels(y):
    valid = y["valid"]
    end = y["end"]
    return dict(
        drop=valid,
        late=valid & (y["lag"] > 128),
        never=end == 0,
        temporary=end == 1,
        recover=valid & (end > 0),
        held=valid & (end >= 2),
        payback=end == 2,
        down=end < 2,
    )


def rate(z, t, i, q, w, flip=False):
    u, p, y = parts(z, t, i, q, flip)

    def cat(a, b):
        return (a * a).sum(1) + 1 - 2 * a[np.arange(len(a)), b]

    def joint(a, k):
        return cat(np.c_[a, u[:, 240]], np.where(y["valid"], k, a.shape[1]))

    true = labels(y)
    out = {k: (v - true[k]) ** 2 for k, v in values(p).items()}
    out.update(
        full=cat(u, y["code"]),
        fate=joint(p.sum((1, 2, 3)), y["end"]),
        victim=joint(p.sum((2, 3, 4)), y["victim"] % 5),
        source=joint(p.sum((1, 3, 4)), np.where(y["source"] < 10, y["source"] % 5, 5)),
        win=(w - z["frame"].win.to_numpy(float)[i]) ** 2,
    )
    if not flip:
        k = z["i"][i]
        focus = p[np.arange(len(i)), k % 5]
        out["killer"] = (focus.sum((1, 2, 3)) - (y["victim"] == k)) ** 2
        out["ally"] = (p.sum((1, 2, 3, 4)) - focus.sum((1, 2, 3)) - (y["valid"] & (y["victim"] != k))) ** 2
    return out


def uniform(z, i, q):
    p = q[:, :, :240].reshape(-1, 2, 5, 48)
    valid = z["live"][i].reshape(-1, 2, 5, 1)
    v = valid * p.sum(2, keepdims=True) / valid.sum(2, keepdims=True)
    np.testing.assert_allclose(v.sum(2), p.sum(2), atol=2.0e-6)
    return np.concatenate([v.reshape(-1, 2, 240), q[:, :, 240:]], 2)


def compare(z, d, i, s, pool, cases, rows):
    for scope, g in panels(z, i).items():
        if len(g) < 20:
            continue
        stat = bootstrap(d, z["r"][i[g]])
        for model, ref in cases:
            pred, old = (pool[k][int(scope == "opposing")] for k in [model, ref])
            for task, vals in pred.items():
                if scope != "opening" and task not in ("full", "drop", "held", "down", "victim", "win"):
                    continue
                if ref == "uniform" and task not in ("full", "victim", "killer", "ally"):
                    continue
                a = old[task][g]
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
                if scope == "opening" and task == "full":
                    print(s, model, ref, a.mean(), b.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def evaluate(z, t, i, q, w):
    return [rate(z, t, i, q, w, k) for k in (False, True)]


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for k in keys:
            i, q, w = read(z, s, k)
            pool[k] = evaluate(z, t, i, q, w)
            if k == "relay":
                pool["uniform"] = evaluate(z, t, i, uniform(z, i, q), w)
        compare(z, d, i, s, pool, [("relay", k) for k in keys[1:] + ("uniform",)], rows)
    pd.DataFrame(rows).to_csv(OUT / "quartzscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
