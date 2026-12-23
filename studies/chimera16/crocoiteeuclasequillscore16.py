"""Forecast the next victim and whether the landmark shooter dies next."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalinerace16 import losses, score, units
from crocoiteeuclasepearldata16 import OUT
from crocoiteeuclasepearlrefresh16 import next_death, old
from crocoiteeuclasequillnet16 import CLOCKS, SPLITS, load, path


def complete(v):
    return np.c_[v, 1 - v.sum(1)]


def reference(split):
    with np.load(old("gradient")) as f:
        return next_death(f[split] * 1.025, np.full(len(f[split]), 128))


def costs(a, p):
    y = a["y"]
    i = np.arange(len(y))
    j = a["killer"]
    return np.c_[
        ((complete(p) - complete(y.astype(float))) ** 2).sum(1),
        -np.log((complete(p) * complete(y.astype(float))).sum(1).clip(1e-12)),
        losses(y[i, j].astype(float), p[i, j]),
        (p.sum(1) - y.sum(1)) ** 2,
    ]


NAMES = ["joint", "log", "return", "return_log", "event"]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    stable = a["ok"] & np.logical_and.reduce([a[str(h) + "_valid"] for h in CLOCKS])
    with np.load(path("net")) as f:
        for split in SPLITS:
            k = split + "_"
            ref = reference(split)
            for h in CLOCKS[1:]:
                j = str(h) + "_"
                keep = a[j + "valid"] & a["ok"]
                damage = a[j + "damage"].any(1)
                shot = a[j + "shot"].any(1)
                step = a[j + "step"].any(1)
                groups = units(
                    dict(r=ids),
                    r,
                    dict(
                        all=keep,
                        fixed=stable,
                        damage=keep & damage,
                        shots=keep & shot & ~damage,
                        steps=keep & step & ~shot & ~damage,
                        quiet=keep & ~(shot | step | damage),
                    ),
                )
                pred = dict(initial=f[k + "0_base"], baseline=ref, base=f[k + j + "base"])
                if h in (8, 16, 24):
                    pred.update(cue=f[k + j + "cue"], original_cue=f[k + "0_cue"])
                if h == 16:
                    for name in ("move", "help", "sham", "prior", "wrong", "change"):
                        pred[name] = f[k + j + name]
                values = {name: costs(a, v) for name, v in pred.items()}
                for target in ("base", "cue", "help") if h == 16 else ("base",):
                    score(
                        rows,
                        d,
                        groups if target == "base" else {"all": groups["all"]},
                        split,
                        "tick" + str(h),
                        values,
                        NAMES,
                        target,
                    )
                if split == "strict":
                    print(
                        h,
                        keep.sum(),
                        stable.sum(),
                        np.bincount(np.select([damage, shot, step], [1, 2, 3], default=0)[keep]),
                    )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequillscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
