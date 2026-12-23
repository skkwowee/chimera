"""Direct T win conditional on the impact report. Test whether
a teammate can already contest the shooter, then widen to all
ten players. Controls move attention among allies or use older
angles. Same current resources throughout. No next poses.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import degrees, rays
from crocoiteonsetprice16 import at, data, g, m, plans, rotate, state


def designs(d, z):
    x = state(d, z)["report"]
    q = np.arange(len(x))
    i, j = z["i"], z["j"]
    sign = np.where(j < 5, 1, -1)
    slot = np.arange(10)
    live = z["live"]
    other = (slot // 5 == j[:, None] // 5) & (slot != j[:, None]) & live
    peer = rotate(live)
    visible = rays(z)

    def exposure(t, key):
        a = at(z, [-32, -16, -1][t])
        view = visible[:, t, :, :, 0] & live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
        aim = view * np.exp(-degrees(a) / 10)
        if key == "flash":
            aim = aim * (a[:, :, 14, None] <= 0)
        source = peer[q, i] if key == "swap" else i
        cover = np.c_[
            (view[q, :, source] & other).any(1), (aim[q, :, source] * other).max(1), aim[q, i, j], aim[q, j, i]
        ]
        return cover * sign[:, None], aim

    base, aim = exposure(2, "base")
    pre, _ = exposure(0, "base")
    mid, _ = exposure(1, "base")
    swap, _ = exposure(2, "swap")
    flash, _ = exposure(2, "flash")
    pose = at(z, -1)
    hp = pose[:, :, 5].copy() / 100
    hp[q, j] = (hp[q, j] - z["dmg"] / 100).clip(0)
    armor = pose[:, :, 6] > 0
    weight = live * (0.5 + 0.5 * hp) * (0.7 + 0.3 * armor)
    side = np.where(slot < 5, 1.0, -1.0)
    aim0 = aim.copy()
    aim0[q, j] *= (hp[q, j] > 0)[:, None]
    aim0[q, :, j] *= (hp[q, j] > 0)[:, None]

    def pressure(a):
        return np.c_[(a.max(1) * side).sum(1), (a.max(2) * side).sum(1), (a.max(1) * weight * side).sum(1)]

    return dict(
        report=x,
        cover=np.c_[x, base],
        support=np.c_[x, base[:, :2]],
        duel=np.c_[x, base[:, 2:]],
        pre=np.c_[x, pre],
        mid=np.c_[x, mid],
        swap=np.c_[x, swap],
        flash=np.c_[x, flash],
        sequence=np.c_[x, pre, mid, base],
        wide=np.c_[x, base, pressure(aim)],
        surviving=np.c_[x, base, pressure(aim0)],
    )


def main():
    d, z, _ = data()
    x = designs(d, z)
    win = d.win.to_numpy()[z["r"]].astype(float)
    hp = at(z, -1)[np.arange(len(win)), z["j"], 5]
    units = plans(z, z["live"].any(1))
    for k, h in dict(fatal=z["dmg"] >= hp, live=z["dmg"] < hp, shared=x["support"][:, -2] != 0).items():
        units[k] = plans(z, h)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = {}
        for k, v in x.items():
            if split != "strict" and k not in ("report", "cover", "sequence", "surviving", "wide", "swap"):
                continue
            h = np.zeros(len(x[k]))
            for tr, te in zip(*cv, strict=True):
                train, st = m.transform(v, tr)
                h[te] = m.expit(st(v[te]) @ m.logistic(train, win[tr], penalty=120))
            p[k] = h
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((v - win) ** 2)[:, None]) for k, v in p.items()}
            for k, v in err.items():
                if k != "cover":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        k + "_vs_cover",
                        ["win"],
                        v,
                        err["cover"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteonsetcover.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
