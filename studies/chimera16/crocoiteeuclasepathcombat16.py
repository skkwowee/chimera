"""Test exchange forecasts and their fixed translation to T-side round odds."""

import numpy as np
import pandas as pd
from crocoiteeuclasepathexchange16 import FILE, NAMES, OUT, development, sample
from crocoitephenakitescore16 import FIT, PRICE, STATE, odds, score, units
from scipy.special import expit


def values(a, hp, p):
    q, j, u, s = a["q"], a["j"], a["u"], a["s"]
    sign = np.where(u < 5, 1.0, -1.0)

    def total(v):
        return np.bincount(3 * q + j, weights=sign * v, minlength=3 * len(s)).reshape(-1, 3)

    kill, death, loss, safe, traded, fall, late, late_fall = p[:, :8].T
    return dict(
        frag=total(kill),
        death=-total(death),
        hp=-total(loss * hp[q, j, u] / 100),
        safe=total(safe),
        swing=0.5 * total(safe - fall),
        late=0.5 * total(late - late_fall),
        balance=0.5 * total(kill - death),
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(STATE) as st, np.load(PRICE) as pr, np.load(FIT) as f:
        q, s, j, y = a["q"], a["s"], a["j"], a["y"]
        for bank in (st, pr, f):
            np.testing.assert_array_equal(s, bank["s"])
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, blind=a["blind"], visible=~a["blind"]))
        r, t = np.where(st["ok"][:, 1:4])
        np.testing.assert_array_equal(np.unique(q * 3 + j), r * 3 + t)
        win = st["y"][r]
        hp = st["hp"]
        actual = values(a, hp, y)
        np.testing.assert_allclose(
            actual["hp"][r, t],
            st["effects"][r, t + 1, 0] - (hp[r, t] - hp[r, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100,
            atol=1e-6,
        )
        panel = units(meta, r, dict(all=r >= 0, first=t == 0, later=t > 0))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k[len(key) :]: a[k].astype(float) for k in a.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pp.items()}
            score(rows, d, groups, split, "actor", {k: p[:, :3] for k, p in costs.items()}, NAMES[:3], "full")
            score(
                rows,
                d,
                groups,
                split,
                "actor",
                {k: p[:, 3:] for k, p in costs.items() if k != "direct"},
                NAMES[3:],
                "full",
            )
            combat = odds(pr[key + "combat"])[r] + (hp[r, t] - hp[r, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
            fresh = odds(f[key + "fresh"][r, t - 1])
            fresh[t == 0] = odds(f[key + "old"][r[t == 0], 0])
            for head, prior in (("combat", combat), ("fresh", fresh)):
                rates = {"base": np.zeros_like(prior)}
                for mode, p in pp.items():
                    v = values(a, hp, p)
                    for name, m in v.items():
                        if mode == "direct" and name not in ("frag", "death", "hp", "balance"):
                            continue
                        rates[mode + "_" + name] = m[r, t]
                        if mode == "full" and name in ("hp", "safe", "swing"):
                            rates["half_" + name] = 0.5 * m[r, t]
                            rates["reverse_" + name] = -m[r, t]
                losses = {k: ((expit(prior + v) - win) ** 2)[:, None] for k, v in rates.items()}
                score(rows, d, panel, split, head, losses, ["win"], "base")
                for name in ("hp", "safe", "swing"):
                    score(
                        rows,
                        d,
                        panel,
                        split,
                        head + "_" + name,
                        {k: v for k, v in losses.items() if k.endswith("_" + name)},
                        ["win"],
                        "full_" + name,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathcombat.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
