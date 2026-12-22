"""Dioptase. Score nonlethal damage and the health a side retains.

Primary comparison is Brier for a surviving player who suffers
additional HP loss, factoring through survival versus a separate
direct prediction. Always include every live slot. Compare final HP
for the whole roster including zero for deaths. Every player receives
equal weight within their injury read. HP units are hundreds.
Frozen preserves the same predicted death odds and ignores nonfatal
damage. Rotated permutes conditional wounds among living teammates.
The remaining components retain fixed Euclase definitions. All
forecasts are spectator-only on development reads.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, SPLIT, boot, read
from bastnasitebay16 import path as bay
from dioptasenet16 import TEST, base, future, path
from euclasescore16 import data as source
from euclasescore16 import scopes
from monaziteear16 import indices


def data():
    z = source()
    hp = future(z["t"])
    z["hp"] = hp[:, :, 0] / 100
    z["last"] = hp[:, :, 1] / 100
    z["wound"] = (z["last"] > 0) & (z["last"] < z["hp"])
    np.testing.assert_array_equal(z["hp"], z["t"]["pos"][:, :, 3, 5].astype(float) / 100)
    np.testing.assert_array_equal(z["last"] > 0, z["t"]["live"] & ~z["loss"].astype(bool))
    return z


def project(z, p, key):
    t = z["t"]
    live = t["live"]
    survive = live - p["death"].astype(float)
    wound = p["wound"].astype(float)
    fraction = p["cost"].astype(float)
    if key == "frozen":
        wound = wound * 0
        fraction = fraction * 0
    if key == "rotated":
        i = np.arange(len(live))[:, None]
        j = indices(live)

        def perm(a):
            return (a / survive.clip(1e-6))[i, j] * survive

        wound = perm(wound)
        fraction = perm(fraction)
    if key != "direct":
        assert (wound <= survive + 3e-5).all()
    assert (fraction <= wound + 1e-6).all()
    hp = z["hp"] * (survive - fraction).clip(0, 1)
    return hp, wound, survive


def price(z, s):
    with np.load(bay(s)) as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        return f["cost"], f["bay"], f["base"]


def balance(h):
    return h[:, :5].sum(1) - h[:, 5:].sum(1)


def measure(z, p, table, key):
    hp, wound, survive = project(z, p, key)
    live = z["t"]["live"]

    def avg(x):
        return (x * live).sum(1) / live.sum(1)

    err = hp - z["last"]
    over = (wound - survive).clip(0)
    value = (p["count"] * table).sum(1)
    action = (p["turn"] - z["first"]) ** 2
    return dict(
        wound=avg((wound - z["wound"]) ** 2),
        hp=avg(err**2),
        balance=balance(err) ** 2,
        total=err.sum(1) ** 2,
        excess=avg(over),
        death=avg((p["death"] - z["loss"]) ** 2),
        first=avg(action.sum(2)),
        damage=((p["hit"] - z["hit_y"]) ** 2).sum((1, 2)),
        trade=((p["reply"] - z["reply_y"]) ** 2).sum((1, 2)),
        head=(p["head"] - z["y"]) ** 2,
        win=(value - z["y"]) ** 2,
    )


def main():
    z = data()
    masks = scopes(z)
    masks["thin"] = np.flatnonzero(z["count"].min(1) <= 2)
    stats = {k: boot(z, i) for k, i in masks.items()}
    rows = []
    for s in SPLIT:
        table, _, direct = price(z, s)
        primary = read(z, s, "factor", path)
        q = measure(z, primary, table, "factor")
        for k in ("direct", "ready", "frozen", "rotated", "objective") + (TEST if s == "strict" else ()):
            if k == "objective":
                against = {"win": (direct - z["y"]) ** 2}
            elif k == "ready":
                prior = read(z, s, "ready", base)
                prior.update(cost=0 * prior["death"], wound=0 * prior["death"])
                against = measure(z, prior, table, k)
                against = {c: a for c, a in against.items() if c not in ("wound", "excess")}
            elif k in ("frozen", "rotated"):
                against = measure(z, primary, table, k)
                against = {c: a for c, a in against.items() if c in ("hp", "total", "balance", "wound")}
            else:
                against = measure(z, read(z, s, k, path), table, k)
            for tag, i in masks.items():
                if k in TEST and tag not in ("all", "active", "wait", "empty", "first_all"):
                    continue
                for task, v in against.items():
                    a, b = q[task][i], v[i]
                    rows.append(
                        dict(
                            split=s,
                            scope=tag,
                            ref=k,
                            task=task,
                            n=len(i),
                            score=a.mean(),
                            base=b.mean(),
                            **stats[tag](b - a),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dioptasescore.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and task=='wound' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    main()
