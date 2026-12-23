"""Fixed updates based on predicted exact pair outcomes."""

import numpy as np
import pandas as pd
from crocoiteeuclasepathpool16 import ACTOR, FILE, OUT, connect, development, sample, score, units
from crocoitephenakitescore16 import PRICE, STATE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(ACTOR) as b, np.load(STATE) as st, np.load(PRICE) as pr:
        s, q, j, u = b["s"], b["q"], b["j"], b["u"]
        for f in (pr, st):
            np.testing.assert_array_equal(s, f["s"])
        k, flip, aggregate = connect(a, b)
        r, t = np.where(st["ok"][:, 1:])
        win = st["y"][r]
        side = np.where(u < 5, 1.0, -1.0)
        hp = st["hp"]

        def pack(v):
            return np.bincount(q * 3 + j, weights=side * v, minlength=3 * len(s)).reshape(len(s), 3)[r, t]

        groups = units(dict(r=z["r"][s]), r, dict(all=r >= 0, first=t == 0, later=t > 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            prior = odds(pr[key + "combat"])[r] + (hp[r, t] - hp[r, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
            actor = b[key + "full"]
            rates = dict(
                base=np.zeros(len(r)), actor=pack(actor[:, 0]), actor_hp=-pack(actor[:, 2] * hp[q, j, u] / 100)
            )
            for mode in ("full", "freeze", "quick", "wrong"):
                p = a[key + mode]
                frag = (p[:, 6] + p[flip, 7]) / 2
                rates[mode] = pack(aggregate(frag))
                rates[mode + "_safe"] = pack(aggregate(p[:, 8]))
                if mode == "full":
                    rates.update(
                        half=0.5 * rates[mode],
                        reverse=-rates[mode],
                        blend=0.5 * (rates[mode] + rates["actor_hp"]),
                        weighted=-pack(aggregate(frag[flip]) * hp[q, j, u] / 100),
                        hit=pack(aggregate(p[:, 3])),
                    )
            costs = {name: ((expit(prior + v) - win) ** 2)[:, None] for name, v in rates.items()}
            for ref in ("base", "full"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
