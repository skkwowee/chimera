"""Compare fixed log-odds updates on the same three current clocks.
Only post-baseline clocks with an eligible next interval enter scoring."""

import numpy as np
import pandas as pd
from crocoitephenakitescore16 import FIT, PRICE, STATE, odds
from crocoitespodumenecompare16 import FILE, NET, OUT, development, models, sample, score, units
from scipy.special import expit


def values(a, b, state, split):
    q, j, u = a["q"], a["j"], a["u"]
    sign = np.where(u < 5, 1.0, -1.0)
    hp = state["hp"]

    def total(v):
        return np.bincount(q * 4 + j, weights=sign * v, minlength=4 * len(hp)).reshape(-1, 4)

    def change(v):
        return v[:, 1:] - v[:, :1]

    pp = models(a, b, split)
    rates = {}
    for mode in ("full", "flat", "pool", "static", "wrong", "stale", "solo", "mute", "ind_full"):
        p = pp[mode]
        safe, traded, lost = p[:, :3].T
        secure = total(safe)
        swing = 0.5 * total(safe - lost)
        kill = total(safe + traded)
        rates[mode] = change(swing)
        if mode == "pool":
            rates.update(
                secure=change(secure),
                frag=change(kill),
                current=swing[:, 1:],
                half=0.5 * change(swing),
                reverse=-change(swing),
                safe_now=secure[:, 1:],
                kill_now=kill[:, 1:],
            )
    for mode in ("direct", "full"):
        p = b[split + "_" + mode]
        rates[mode + "_death"] = -change(total(p[:, 5]))
        rates[mode + "_kill"] = change(total(p[:, 6]))
        rates[mode + "_hp"] = -change(total(p[:, 11] * hp[q, j, u] / 100))
        rates[mode + "_damage"] = change(total(p[:, 8]))
    return rates


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(NET) as b, np.load(STATE) as st, np.load(PRICE) as pr, np.load(FIT) as f:
        s = a["s"]
        for h in (b, st, pr, f):
            np.testing.assert_array_equal(s, h["s"])
        q, j = np.where(a["ok"][:, 1:])
        y = st["y"][q]
        hp = st["hp"]
        groups = units(
            dict(r=z["r"][s]),
            q,
            dict(all=q >= 0, quiet=(hp[q, j + 1] == hp[q, 0]).all(1), changed=(hp[q, j + 1] != hp[q, 0]).any(1)),
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + st["effects"][q, j, 0]
            fresh = odds(f[key + "fresh"][q, j])
            rates = values(a, b, st, split)
            for label, prior in (("combat", base), ("fresh", fresh)):
                pp = {k: expit(prior + v[q, j]) for k, v in rates.items()}
                pp["base"] = expit(prior)
                costs = {k: ((p - y) ** 2)[:, None] for k, p in pp.items()}
                score(rows, d, groups, split, label, costs, ["win"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
