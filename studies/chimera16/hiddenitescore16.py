"""Hiddenite. Score injury with survival jointly with team loss direction.

Sum squared errors for three disjoint events. Each requires further
injury and survival, and one of fewer, equal or more casualties for
the injured side. Also report the full four-way score including no
such injury. The collapse control preserves each slot's predicted
survival by exchange and total injury probability but redistributes
injury in proportion to survival across exchange outcomes. For a
diagnostic only, score injury among actual survivors after revealing
the actual exchange direction. All main scores are prospective with
equal impact weight and series intervals at fixed predictions.
"""

import numpy as np
import pandas as pd
from hiddenitenet16 import TEST, path
from prehnitenet16 import path as race
from prehnitescore16 import LAW, OUT, SPLIT, boot, data, old, price, read, record, risks, scopes


def states(z):
    d = z["loss"]
    ix = (d[:, :5].sum(1) + 6 * d[:, 5:].sum(1)).astype(int)
    return LAW[ix]


def joint(z, p, flat=False):
    a = p["alive_band"].astype(float)
    w = p["wound_band"].astype(float)
    c = p["cost_band"].astype(float)
    prob = p["count"].astype(float) @ LAW
    np.testing.assert_allclose(a.sum(1) + p["death"], z["t"]["live"], atol=2e-6)
    assert (a <= prob[:, :, None] + 1.0e-6).all()
    if flat:
        den = a.sum(1, keepdims=True).clip(1.0e-30)
        w = a * (w.sum(1, keepdims=True) / den)
        c = a * (c.sum(1, keepdims=True) / den)
    return a, w, c


def score(z, p, flat=False):
    a, w, c = joint(z, p, flat)
    live = z["t"]["live"]
    alive = z["last"] > 0
    tag = states(z)[:, :, None]
    labels = z["wound"][:, None, :] * tag
    error = w - labels

    def avg(x):
        return (x * live).sum(1) / live.sum(1)

    # Two-sided health value and amount of further nonfatal loss in
    # each exchange outcome, before any actual outcome is revealed.
    wear = c * z["hp"][:, None, :]
    obs = (z["hp"] * alive - z["last"])[:, None] * tag
    diff = wear - obs
    net = diff[:, :, :5].sum(2) - diff[:, :, 5:].sum(2)
    known = (w / a.clip(1e-20) * tag).sum(1)
    u = avg((error**2).sum(1))
    return dict(
        joint=u,
        full=u + avg(error.sum(1) ** 2),
        wear=avg((diff**2).sum(1)),
        wear_net=(net**2).sum(1),
        resolve=(((known - z["wound"]) ** 2) * alive).sum(1) / alive.sum(1).clip(1),
    )


def main():
    z = data()
    masks = scopes(z)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        table, _, direct = price(z, s)
        p = read(z, s, "linked", path)
        main = {**score(z, p), **risks(z, p, table)}
        record(rows, s, "linked", "collapse", main, score(z, p, True), masks, stats)
        record(rows, s, "linked", "direct", main, dict(win=(direct - z["y"]) ** 2), masks, stats)
        for k in ("marginal", "race", "dioptase") + (TEST if s == "strict" else ()):
            if k in ("race", "dioptase"):
                other = read(z, s, k, race) if k == "race" else read(z, s, "factor", old)
                ref = risks(z, other, table)
            else:
                other = read(z, s, k, path)
                ref = {**score(z, other), **risks(z, other, table)}
            record(rows, s, "linked", k, main, ref, masks, stats)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hiddenitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
