"""Use only held-out pair scores to tilt the existing 250 ms slot update."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import NAMES, adjust, costs
from crocoiteeuclaseumberprice16 import (
    OUT,
    SPLITS,
    TAIL,
    file,
    integrate,
    load,
    local,
    losses,
    old,
    path,
    refs,
    score,
    shift,
    spread,
    tilt,
    units,
    variants,
)
from crocoiteeuclasewakeopen16 import rotate, store


def signals(b, f, g, split):
    i, j, k = f["i"], f["j"], f["k"]

    def pool(x, target=k):
        p = np.zeros_like(b["alive"], float)
        np.maximum.at(p, (i, target), x)
        return p

    def matrix(x):
        m = np.zeros((*b["alive"].shape, 10))
        m[i, j, k] = x
        return m

    current = g[split + "_dynamic"]
    fixed = g[split + "_fixed"]
    opening, cone, duel = current.T
    move = pool(opening) - pool(fixed[:, 0])
    slot = pool(duel)
    threat = pool(opening)
    out = pool(opening, j)
    rot = rotate(b["alive"])
    row = np.arange(len(rot))[:, None]
    shot = matrix(duel)
    rival = shot.transpose(0, 2, 1)
    imbalance = (shot - rival).sum(1)
    return dict(
        duel=slot,
        open=threat,
        cone=pool(cone),
        fixed=pool(fixed[:, 0]),
        move=move,
        wrongmove=move[row, rot],
        wrong=threat[row, rot],
        imbalance=imbalance,
        attack=out,
        dueldelta=slot - pool(fixed[:, 2]),
        duelwrong=slot[row, rot],
        mutual=np.minimum(out, threat),
        contact=(matrix(opening) * rival).sum(1),
        activity=pool(g[split + "_activity"][:, 0]),
    )


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    with (
        np.load(store("open")) as pairs,
        np.load(store("curve")) as curve,
        np.load(old("gradient")) as g,
        np.load(TAIL) as tail,
        np.load(file("direct")) as hp,
        np.load(local("fit")) as f,
    ):
        for split in SPLITS:
            keep, prior, t, base, health, p, _ = refs(
                b, a, split, 16, g[split] * 1.025, tail[split + "_finish"], hp, f, site
            )
            ref = integrate(t, prior)
            strong = adjust(prior, f[f"{split}_16_16_dosemotion"], f[f"{split}_16_0_dosemotion"], 1)
            groups = units(dict(r=ids), r, dict(all=keep))
            vals = {}

            def evaluate(v, q, t=t, prior=prior, ref=ref, health=health):
                side = dict(variants(prior, q, a["live"]))["side"]
                win = shift(health, integrate(t, side), ref, 1)
                return np.c_[costs(a, v), losses(b["win"], win)]

            vals["base"] = evaluate(p, strong)
            for tag, x in signals(b, pairs, curve, split).items():
                assert not x[~a["live"]].any()
                for weight in (1, 3, 6):
                    vals[tag + str(weight)] = evaluate(tilt(p, x, weight), tilt(strong, x, weight))
            for tag in ("base", "open3"):
                score(rows, d, groups, split, "transfer", vals, NAMES + ["win", "winlog"], tag)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewaketransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
