"""Does supervising the team outcome improve team health or winner prices?"""

import numpy as np
import pandas as pd
from crocoiteeuclasechainjoint16 import FILE, GRID, STATE, development, sample
from crocoiteeuclasechainscore16 import NET, OUT, score, units
from crocoiteeuclasechainseed16 import FILE as SEED
from crocoitephenakitescore16 import PRICE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(STATE) as st, np.load(PRICE) as pr, np.load(NET) as f:
        t, u, s = b["t"], b["u"], b["s"]
        ix = np.unique(t, return_index=True)[1]
        q, j = b["q"][ix], b["j"][ix]
        for bank in (st, pr, f):
            np.testing.assert_array_equal(s, bank["s"])
        hp = st["hp"]
        side = np.where(np.arange(10) < 5, 1.0, -1.0)
        delta = (hp[q, j] - hp[q, 0]) @ side / 100
        diff = (hp[q, j + 2] - hp[q, j]) @ side / 100
        mass = hp[q[t], j[t], u] / 100

        def signed(v):
            return np.bincount(t, weights=side[u] * v)

        win = pr["y"][q]
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, multiple=np.bincount(t, weights=b["overlap"] >= 2) > 0, first=j == 0))
        actors = units(meta, q[t], dict(all=t >= 0))
        y = b["y"][:, [2, 1, 0]]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + delta
            pp = {k[len(key) :]: a[k] for k in a.files if k.startswith(key)}
            pp["prior"] = f[key + "full"][:, [2, 1, 0]]
            pp["mix"] = (pp["team"] + pp["prior"]) / 2
            with np.load(SEED) as extra:
                for mode in ("base", "strong", "both"):
                    pp[mode + "_avg"] = (pp[mode] + extra[key + mode + "177"] + extra[key + mode + "3207"]) / 3
                for seed in ("177", "3207"):
                    a0 = extra[key + "base" + seed]
                    a1 = extra[key + "strong" + seed]
                    a2 = extra[key + "both" + seed]
                    score(
                        rows,
                        d,
                        {"all": groups["all"]},
                        split,
                        seed,
                        {
                            k: ((diff + signed(mass * v[:, 0])) ** 2)[:, None]
                            for k, v in dict(base=a0, strong=a1, both=a2).items()
                        },
                        ["hp"],
                        "base",
                    )
            score(
                rows,
                d,
                actors,
                split,
                "actor",
                {k: (v - y) ** 2 for k, v in pp.items()},
                ["loss", "death", "kill"],
                "base",
            )
            changes = {k: -signed(mass * v[:, 0]) for k, v in pp.items()}
            changes["zero"] = diff * 0
            costs = {
                k: np.c_[
                    (v - diff) ** 2,
                    (expit(base + v) - win) ** 2,
                    (expit(base + 0.5 * v) - win) ** 2,
                    (expit(hp[q, j] @ side / 100 + v) - win) ** 2,
                ]
                for k, v in changes.items()
            }
            for ref in ("base", "zero", "prior", "base_avg"):
                score(
                    rows,
                    d,
                    groups if ref == "base" else {"all": groups["all"]},
                    split,
                    ref,
                    costs,
                    ["hp", "win", "half", "simple"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechainprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
