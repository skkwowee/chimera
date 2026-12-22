"""Lavender. Does explicitly conditioning the outcome on whether
a T is still alive when the defuse begins help? Sum Brier over 151
categories at development gun kills. 'Product' removes dependence
between contest and outcome given CT, start window and winner,
preserving their separate probabilities. Intervals resample series
with fitted predictions fixed. Quick includes deaths.
"""

import numpy as np
import pandas as pd
from heatherscore16 import bootstrap, brier, development, first
from lavendernet16 import MAIN, OUT, SPLITS, TEST, cohort, data, path
from lavendernet16 import label as code


def read(z, s, key, location=path):
    with np.load(location(s, key)) as f:
        i = f["idx"]
        check = np.flatnonzero(z["test_" + s].any(1) & cohort(z))
        np.testing.assert_array_equal(i, check)
        np.testing.assert_array_equal(z["r"][i], f["r"])
        np.testing.assert_array_equal(z["tick"][i], f["tick"])
        raw = f["pred"].astype(float)
    return i, decode(raw[:, :151], raw[:, 151:201].reshape(-1, 10, 5), raw[:, -1])


def decode(dist, act, win):
    dist = dist / dist.sum(1, keepdims=True)
    p = dist[:, :150].reshape(-1, 5, 3, 2, 5)
    return dict(dist=dist, p=p, act=act, win=win, derived=1 - p[..., :3].sum((1, 2, 3, 4)))


def product(model):
    a = model["p"].copy()
    for q in (a[..., :3], a[..., 3:]):
        q[:] = q.sum(-1, keepdims=True) * q.sum(-2, keepdims=True) / q.sum((-1, -2), keepdims=True).clip(1.0e-30)
    out = decode(np.c_[a.reshape(-1, 150), model["dist"][:, -1]], model["act"], model["win"])
    for axis in (3, 4):
        np.testing.assert_allclose(out["p"].sum(axis), model["p"].sum(axis), atol=1.0e-12)
    return out


def rate(z, i, model):
    hit = code(z)[i]
    alive = z["live"][i]
    role = z["who"][i] - 5
    hold = z["finish"][i]
    yes = role < 5
    under = z["contested"][i]
    quick = yes & (z["hold"][i] <= 64)
    win = z["win"][i]
    assert win[~yes].all()
    p = model["p"]

    def loss(q, y):
        q = q.reshape(len(i), -1)
        return brier(np.c_[q, 1 - q.sum(1)], y)

    profile = p.sum((3, 4))
    tasks = ((model["act"] - z["targets"][i]) ** 2 * alive[:, :, None]).sum(1) / alive.sum(1)[:, None]
    return dict(
        full=brier(model["dist"], hit),
        start=loss(profile, hit // 10),
        time=loss(profile.sum(1), np.where(yes, (hit // 10) % 3, 3)),
        person=loss(profile.sum(2), role),
        any=(model["dist"][:, 150] - (~yes)) ** 2,
        hold=loss(p[..., 0].sum((2, 3)), np.where(hold, role, 5)),
        contested=loss(p[:, :, :, 1].sum((2, 3)), np.where(under, role, 5)),
        pressure=(p[:, :, :, 1].sum((1, 2, 3)) - under) ** 2,
        short=loss(p[..., [1, 3]].sum((2, 3, 4)), np.where(quick, role, 5)),
        short_under=loss(p[:, :, :, 1][..., [1, 3]].sum((2, 3)), np.where(quick & under, role, 5)),
        hold_under=loss(p[:, :, :, 1, 0].sum(2), np.where(hold & under, role, 5)),
        outcome=loss(p.sum((1, 2, 3)), np.where(yes, hit % 5, 5)),
        win=(model["derived"] - win) ** 2,
        direct_win=(model["win"] - win) ** 2,
        death=tasks[:, 0],
        damage=tasks[:, 1],
        shot=tasks[:, 2],
        approach=tasks[:, 3],
        away=tasks[:, 4],
    )


def panels(z, i):
    r, t = z["r"][i], z["tick"][i]
    k = np.flatnonzero(z["active"][i])
    first_k = k[first(r[k], t[k], -k)]
    return dict(
        kill=k,
        first=first_k,
        multiple=k[z["live"][i[k], 5:].sum(1) > 1],
        late=k[z["age"][i[k]] >= 25 * 64],
        regular=np.flatnonzero(z["idx"][i] < 0),
    )


def compare(d, z, i, s, pool, tests, rows):
    for label, j in panels(z, i).items():
        stat = bootstrap(d, z["r"][i[j]])
        for model, ref in tests:
            for task, x in pool[model].items():
                if label != "kill" and task not in ("full", "person", "hold", "contested", "short_under", "win"):
                    continue
                old = pool[ref][task][j]
                new = x[j]
                rows.append(
                    dict(
                        split=s,
                        scope=label,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(j),
                        base=old.mean(),
                        score=new.mean(),
                        **stat(old - new),
                    )
                )
                if label == "kill" and task == "full":
                    print(s, model, ref, old.mean(), new.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)


def main():
    z = data()
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        tests = TEST if s == "strict" else ()
        for key in MAIN + tests:
            i, p = read(z, s, key)
            pool[key] = rate(z, i, p)
            if key == "condition":
                pool["product"] = rate(z, i, product(p))
        compare(d, z, i, s, pool, [("condition", ref) for ref in ("parallel", "product", "joint") + tests], rows)
    pd.DataFrame(rows).to_csv(OUT / "lavenderscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
