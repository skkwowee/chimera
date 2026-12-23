"""Evaluate damage, named outcomes and timing on identical isolated 2v1s."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistgroup16 import FILE as GROUP
from crocoiteeuclaseduelistmerge16 import merge
from crocoiteeuclaseduelistscore16 import FILE, GRID, NET, OUT, PRIOR, SPLITS, development, pack, sample, score, units
from crocoiteeuclaseduelisttrio16 import KIT, sequences


def extract(a, v, loss, edge):
    ix = v["ix"]
    solo = v["solo"]
    other = v["allies"]
    y = v["outcome"]
    alone = loss[ix, solo]
    pair = loss[ix[:, None], other].sum(1)
    lone = v["lone"]
    two = v["pair"]
    # Each channel receives proportional share of the marginal probability.
    # Marginal kill is capped at one even for a double kill.
    p = edge[lone[:, None], other % 5, 1].sum(1)
    h = edge[two, solo[:, None] % 5, 1]
    k = 1 - (1 - h).prod(1)
    return np.c_[
        (alone - pair - y[:, 8]) ** 2,
        (alone - y[:, 6]) ** 2,
        (pair - y[:, 7]) ** 2,
        (p - y[:, 3]) ** 2,
        (k - y[:, 4]) ** 2,
    ]


def main():
    rows = []
    z = sample()
    d = development()[0]
    with (
        np.load(FILE) as a,
        np.load(GRID) as b,
        np.load(KIT) as kit,
        np.load(NET) as f,
        np.load(PRIOR) as p,
        np.load(GROUP) as g,
    ):
        v = sequences(a, b, z, kit)
        q = v["q"]
        plan = units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, both=v["both"], other=~v["both"]))
        for split in SPLITS:
            key = split + "_"
            pp = {k: f[key + k] for k in ("one", "two", "independent", "wrong")}
            pp.update({k: g[key + k] for k in ("trio", "rotated", "project", "fan", "mix")})
            pp["base"] = p[key + "base"]
            loss = {k: pack(a, w[:, 0]) for k, w in pp.items()}
            edge = {k: w[:, 3:].reshape(-1, 5, 3) for k, w in pp.items()}
            costs = {k: extract(a, v, loss[k], edge[k]) for k in pp}
            for ref, keys in (("one", list(pp)), ("trio", ["rotated", "project", "fan"])):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "trio",
                    {k: costs[k] for k in dict.fromkeys([ref, *keys])},
                    ["swing", "solo_hp", "duo_hp", "solo_death", "duo_death"],
                    ref,
                )
            for method in ("global", "project"):
                merged = merge(a, loss["independent"], loss["one"], method, "variance")
                costs[method + "_merge"] = extract(a, v, merged, edge["one"])
            score(
                rows,
                d,
                plan,
                split,
                "reconcile",
                {k: costs[k][:, :3] for k in ("one", "global_merge", "project_merge")},
                ["swing", "solo_hp", "duo_hp"],
                "one",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistlocal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
