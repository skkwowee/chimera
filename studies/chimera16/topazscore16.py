"""Topaz. Score both pairs before either event happens.

Forecasts include all no-event and unnamed outcomes as null. Hold
the Link mass on named loss and recovery fixed for the identity
comparison. Additionally distribute that mass equally over legal
living replies given the same first pair and response type. Series
intervals at fixed development predictions. Overlapping panels.
"""

import numpy as np
import pandas as pd
from sapphirescore16 import bootstrap, development, panels, rate, truth
from topaznet16 import MAIN, OUT, SPLITS, TEST, K, V, load, path, relation, targets


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["test"][s].any(0) & z["active"]))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"]
        a = f["pair"]
    live = z["live"][i]
    legal = live[:, V] & live[:, K]
    assert not a[~legal].any() and not a.transpose(0, 2, 1)[~legal].any()
    return i, p[:, :721], p[:, -1], a


def slices(z, i, a):
    b = np.arange(len(i))
    h = z["i"][i] // 5
    x = a.reshape(-1, 2, 25, 2, 25)[b, h]
    return x[b, :, 1 - h], x[b, :, h]


TRADE = np.arange(25)[:, None] % 5 == np.arange(25) // 5
REPEAT = np.arange(25)[:, None] % 5 == np.arange(25) % 5


def observed(z, t, j):
    drop = truth(z, t, j)["drop"] & t["named"][j]
    a, b = t["one"][j] % 25, t["two"][j] % 25
    r = drop & (t["end"][j] != 3)
    s = drop & ~r
    return dict(
        recover=r,
        through=s,
        trade=r & TRADE[a, b],
        other=r & ~TRADE[a, b],
        repeat=s & REPEAT[a, b],
        ally=s & ~REPEAT[a, b],
        first=a,
        second=b,
    )


def sums(x, y):
    return dict(
        recover=x.sum((1, 2)),
        through=y.sum((1, 2)),
        trade=(x * TRADE).sum((1, 2)),
        other=(x * ~TRADE).sum((1, 2)),
        repeat=(y * REPEAT).sum((1, 2)),
        ally=(y * ~REPEAT).sum((1, 2)),
    )


def spread(z, j, x):
    live = z["live"][j]
    legal = live[:, V] & live[:, K]
    h = z["i"][j] // 5
    mask = legal.reshape(len(j), 2, 25)[np.arange(len(j)), 1 - h]
    code = relation()[:25, 25:]
    q = np.zeros_like(x)
    for k in [1, 2]:
        ok = (code == k)[None] & mask[:, None, :]
        total = (x * (code == k)).sum(2, keepdims=True)
        q += ok * total / ok.sum(2, keepdims=True).clip(1)
    np.testing.assert_allclose(x.sum(2), q.sum(2), atol=1.0e-6)
    return q


def measure(z, t, i, q, w, a, reference):
    x, y = slices(z, i, a)
    b = observed(z, t, i)
    actual = b["first"] * 25 + b["second"]
    row = np.arange(len(i))
    out = {k: (p - b[k]) ** 2 for k, p in sums(x, y).items()}

    def score(p, yes, label=actual):
        p = p.reshape(len(i), -1)
        n = p.sum(1)
        return (p * p).sum(1) + (n - yes) ** 2 + yes * (1 - 2 * p[row, label])

    def same(p):
        r = p.sum((1, 2))
        return p * (reference / r.clip(1.0e-16))[:, None, None]

    r = b["recover"]
    out.update(
        chain=score(x, r),
        held=score(same(x), r),
        first=score(x.sum(2), r, b["first"]),
        reply=score(x.sum(1), r, b["second"]),
        helper=score(x.sum(1).reshape(-1, 5, 5).sum(1), r, b["second"] % 5),
        target=score(x.sum(1).reshape(-1, 5, 5).sum(2), r, b["second"] // 5),
        sweep=score(y, b["through"]),
    )
    out["nll"] = -np.log(np.where(r, x.reshape(-1, 625)[row, actual], 1 - x.sum((1, 2))).clip(1.0e-12))
    aux = rate(z, t, i, q, w)
    out.update({key: aux[key] for key in ("path", "win", "pair", "drop", "back", "answer", "full")})
    return out


def evaluate(models, tests, location, dest):
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        keys = models + (tests if s == "strict" else ())
        pool = {}
        for key in keys:
            i, q, w, a = read(z, s, key, location(key))
            if key == "link":
                x, y = slices(z, i, a)
                ref = x.sum((1, 2))
                alt = a.copy()
                h = z["i"][i] // 5
                alt.reshape(-1, 2, 25, 2, 25)[np.arange(len(i)), h, :, 1 - h] = spread(z, i, x)
                pool["spread"] = measure(z, t, i, q, w, alt, ref)
                del alt
            pool[key] = measure(z, t, i, q, w, a, ref)
        for scope, g in panels(z, t, i).items():
            if scope not in ("ahead", "opening", "middle", "first", "all"):
                continue
            stat = bootstrap(d, z["r"][i[g]])
            cases = [("link", k) for k in keys[1:] + (("spread",) if tests else ())]
            if not tests:
                cases.append(("branch", "flat"))
            for model, base in cases:
                for task, b in pool[model].items():
                    if scope != "ahead" and task not in ("chain", "held", "sweep", "path", "win", "reply"):
                        continue
                    if base == "spread" and task not in ("chain", "reply", "helper", "target"):
                        continue
                    v = pool[base][task][g]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=base,
                            model=model,
                            n=len(g),
                            base=v.mean(),
                            score=b[g].mean(),
                            **stat(v - b[g]),
                        )
                    )
                    if scope == "ahead" and task == "chain":
                        print(s, model, base, v.mean(), b[g].mean(), rows[-1]["low"], rows[-1]["high"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / dest, index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(MAIN, TEST, lambda _: path, "topazscore.csv")
