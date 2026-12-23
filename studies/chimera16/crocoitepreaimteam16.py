"""Competing first damage toward the screened opponent across the entire
side, then casualty balance. Every live teammate competes at +32."""

import numpy as np
from crocoitepreaimcombat16 import ROOT, build, development, fit, g, sample, torch
from crocoitetakejoint16 import FILE as JOINT

FILE = ROOT / "crocoitepreaimteam-margin-local.npz"
NAMES = ["win", "self", "ally", "opponent", "none", "early", "trade", "dead", "lead", "behind"]


def team(z):
    a, design = build(z)
    s, w, v, p, q, give, take, vacant = [a[k] for k in ("s", "w", "v", "p", "q", "give", "take", "vacant")]
    ix = np.flatnonzero(vacant & (w == v))
    with np.load(JOINT) as f:
        for k in ("q", "s", "p", "v"):
            np.testing.assert_array_equal(a[k][ix], f[k])
        x, margin, win, aux = [f[k] for k in ("pressure", "margin", "win", "y")]
    mate = vacant & (w != v)
    group = np.searchsorted(q[ix], q[mate])

    def fastest(lag):
        b = np.full(len(ix), 999)
        np.minimum.at(b, group, lag[mate])
        return b

    teammate = fastest(give)
    original = give[ix]
    enemy = np.minimum(take[ix], fastest(take))
    earliest = np.minimum.reduce([teammate, original, enemy])
    origin = (original < teammate) & (original < enemy)
    ally = (teammate < original) & (teammate < enemy)
    counter = enemy < np.minimum(teammate, original)
    cell = np.select([origin, ally, counter], [1, 2, 3], 0)
    joint = 4 * margin + cell
    side = v[ix] < 5
    labels = np.c_[
        win == side,
        origin,
        ally,
        counter,
        cell == 0,
        earliest <= 64,
        aux[:, 10],
        1 - aux[:, 7],
        margin == 2,
        margin == 0,
        np.eye(12)[joint],
    ].astype("f")
    base = design("full")

    def pool(mat):
        b = np.zeros((len(ix), mat.shape[1]), "f")
        np.maximum.at(b, group, mat[mate])
        return b

    def make(mode):
        core = design("base" if mode == "base" else "full")
        aim = a["now"] if mode == "current" else a["aim"]
        # Compact teammate representation. Preserve physical cue conjunctions.
        proj = a["project"]
        ready = aim[:, 1]
        risk = aim[:, 5]
        reach = np.exp(-base[:, 3] / 650)
        detail = np.c_[
            proj,
            a["edge"],
            reach,
            ready,
            risk,
            ready * proj,
            risk * proj,
            reach * ready,
            reach * risk,
            ready * a["edge"],
            risk * a["edge"],
        ]
        pooled = pool(detail)
        own = detail[ix]
        return np.c_[x * np.where(side[:, None], 1, -1), core[ix], own, pooled * (mode != "alone")].astype("f")

    return dict(
        s=s[ix],
        v=v[ix],
        p=p[ix],
        q=q[ix],
        cell=cell,
        margin=margin,
        joint=joint,
        pressure=x,
        win=win,
        y=labels,
        first=earliest,
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = team(z)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "alone", "base", "current", "direct"):
            if split != "strict" and mode in ("current", "direct"):
                continue
            x = make(mode)
            y = a["y"] if mode != "direct" else a["y"][:, 1:5]
            pred = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (343, 344)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:4], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
