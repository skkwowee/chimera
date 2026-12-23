"""Fit current state controls. End-of-round timing never enters inputs.
The clock is elapsed time from the demo round reference."""

import numpy as np
import omphacitecue16 as m
from crocoitebondscore16 import context, first, units
from crocoiteforkscore16 import decode
from crocoiteglanceboard16 import FILE as BOARD
from crocoitepurserisk16 import ROOT, development, g, sample

FILE = ROOT / "crocoitepursestate-odds-local.npz"


def build():
    z = sample()
    d = development()[0]
    with np.load(BOARD) as f:
        s, path = f["s"], f["path"]
        preds = {k: decode(f[k].astype(float)) for k in f.files if k.endswith("_both")}
    _, x, sign = context(z, d, 0, s)
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    pose = z["x"][s, 4]
    live = pose[:, :, 5] > 0
    nt = live[:, :5].sum(1)[:, None]
    nc = live[:, 5:].sum(1)[:, None]
    own = np.array([0, 1, 0, 2, 1, 1, 0, 0])
    opp = np.array([0, 0, 1, 0, 1, 1, 2, 0])
    t = nt - np.where(sign[:, None] < 0, own, opp)
    c = nc - np.where(sign[:, None] < 0, opp, own)
    margin = t - c - (nt - nc)
    illegal = (t < 0) | (c < 0) | ((t == 0) & (c == 0))
    illegal[:, 4] |= np.where(sign < 0, nt[:, 0], nc[:, 0]) == 1
    illegal[:, 5] |= np.where(sign < 0, nc[:, 0], nt[:, 0]) == 1
    i = np.arange(len(s))
    assert not illegal[i, path].any()
    ids, r = np.unique(z["r"][s], return_inverse=True)
    init = np.zeros(len(s), bool)
    init[first(r, z["t"][s], s >= 0, s * 0)] = True
    thin = np.minimum(nt, nc).ravel()
    age = (z["t"][s] - z["start"][s]) / 64
    ratio = np.log((nt + 0.5) / (nc + 0.5))
    counts = np.eye(25)[((nt - 1) * 5 + nc - 1).ravel()]
    hp = pose[:, :, 5] / 100
    gear = pose[:, :, 7] / 4500
    armor = pose[:, :, 6] / 100
    # Curved combat strength proxies, with separate economic controls.
    strength = (0.4 + 0.6 * np.sqrt(hp)) * (0.25 + 0.75 * gear.clip(0, 1)) * (0.85 + 0.15 * armor)
    power = np.stack([hp, gear, armor, strength], 2) * live[:, :, None]
    terms = []
    for v in (gear, hp, strength):
        v = v * live
        a = v[:, :5]
        b = v[:, 5:]
        terms.extend(
            [
                a.max(1) - b.max(1),
                (a.sum(1) / nt[:, 0] - b.sum(1) / nc[:, 0]),
                np.log((a.sum(1) + 0.25) / (b.sum(1) + 0.25)),
            ]
        )
    diff = nt[:, 0] - nc[:, 0]
    clock = np.c_[age * diff, age * ratio[:, 0], (age - 65).clip(0), (age - 85).clip(0)]
    econ = np.column_stack(terms)
    roster = np.c_[x, ratio, counts]
    designs = dict(
        pressure=x,
        roster=roster,
        econ=np.c_[roster, econ],
        clock=np.c_[roster, clock],
        both=np.c_[roster, econ, clock],
        compact=np.c_[x, ratio, econ, clock],
    )
    a = dict(
        s=s,
        path=path,
        win=win,
        t=t,
        c=c,
        margin=margin,
        live=live,
        power=power,
        illegal=illegal,
        thin=thin,
        age=age,
        init=init,
        ids=ids,
        r=r,
    )
    return z, d, a, designs, preds


def plan(a):
    thin = a["thin"]
    return units(
        dict(r=a["ids"]),
        a["r"],
        dict(
            all=thin > 0,
            first=a["init"],
            late=thin <= 2,
            deep=thin >= 3,
            last=thin == 1,
            two=thin == 2,
            slow=a["age"] >= 65,
        ),
    )


def direct(x, y, cv, penalty=120):
    pred = np.zeros_like(y)
    for train, test in zip(*cv, strict=True):
        xx, transform = m.transform(x, train)
        pred[test] = m.expit(transform(x[test]) @ m.logistic(xx, y[train], penalty=penalty))
    return pred


def main():
    z, d, a, designs, _ = build()
    s = a["s"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for key, x in designs.items():
            a[split + "_" + key] = direct(x, a["win"], (tr[:, s], te[:, s]))
        print(split, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
