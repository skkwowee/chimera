"""Sweep paired weight, health units and rival identity."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistnet16 import FILE as NET
from crocoiteeuclaseduelistnet16 import MODES
from crocoiteeuclasestridecompare16 import RESIDUAL
from crocoiteeuclasestrideedge16 import FILE, GRID, OUT, SPLITS, development, sample, score, units
from crocoiteeuclasestrideedge16 import NET as PRIOR
from crocoiteeuclasestridescore16 import NAMES, measures, pack


def bank(f, p, r, key):
    pp = {k: f[key + k][:, :3] for k in MODES}
    pp.update({k: p[key + k][:, :3] for k in ("base", "swing", "source")})
    pp["half"] = r[key + "double"]
    return pp


def losses(a, b, key, pp):
    y = b["y"][:, [2, 1, 0]]
    actors = {k: (v - y) ** 2 for k, v in pp.items()}
    team = {
        k: measures(a["actual"], pack(a, v[:, 0]), a["project"], a[key + "combat"], a["win"]) for k, v in pp.items()
    }
    return actors, team


def groups(a, b, z):
    q = a["q"]
    count = a["size"].max(1)
    meta = dict(r=z["r"][a["s"]])
    plan = units(meta, q, dict(all=q >= 0, pair=count == 2, multi=count > 2, quiet=count == 1))
    actors = units(meta, b["q"], dict(all=b["q"] >= 0))
    return actors, plan


def compare(rows, d, a, b, z, split, pp, refs):
    actors, plan = groups(a, b, z)
    actor, team = losses(a, b, split + "_", pp)
    for ref, keys in refs.items():
        names = dict.fromkeys([ref, *keys])
        score(rows, d, actors, split, "player", {k: actor[k] for k in names}, ["fraction", "dead", "kill"], ref)
        score(rows, d, plan, split, "team", {k: team[k] for k in names}, NAMES, ref)


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(NET) as f, np.load(PRIOR) as p, np.load(RESIDUAL) as r:
        for split in SPLITS:
            pp = bank(f, p, r, split + "_")
            compare(
                rows,
                d,
                a,
                b,
                z,
                split,
                pp,
                dict(
                    base=list(pp),
                    one=["independent", "wrong", "team", "absolute", "direct", "two", "four", "half"],
                    half=["low", "two", "four"],
                ),
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
