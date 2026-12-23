"""Marginalize duel outcomes at fixed HP prices. Other actors contribute
through current odds only, so their deaths are not counted twice."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelcompare16 import FILE, NET, OUT, RISK, THIRD, development, forecasts, sample, score, units
from crocoitephenakitescore16 import PRICE, STATE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(RISK) as a,
        np.load(THIRD) as b,
        np.load(NET) as f,
        np.load(FILE) as joint,
        np.load(STATE) as st,
        np.load(PRICE) as pr,
    ):
        q, j, s = a["q"], a["j"], a["s"]
        for bank in (st, pr):
            np.testing.assert_array_equal(bank["s"], s)
        hp = st["hp"]
        delta = (hp[q, j] - hp[q, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
        y = pr["y"][q]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            truth, pp = forecasts(a, b, f, joint, split)
            risk = a[key + "risk"]
            groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, hot=risk >= 0.4))
            ix = a[key + "index"]
            left = hp[q, j, f["u"][ix]] / 100
            right = hp[q, j, f["v"][ix]] / 100
            x = odds(pr[key + "combat"])[q] + delta
            gain = np.c_[np.zeros(len(q)), right, -left, right - left]
            prices = expit(x[:, None] + gain)
            odds_now = {name: (p * prices).sum(1) for name, p in pp.items()}
            odds_now.update(
                base=expit(x),
                reverse=(pp["joint"] * expit(x[:, None] - gain)).sum(1),
                half=(pp["joint"] * expit(x[:, None] + 0.5 * gain)).sum(1),
                mean=expit(x + (pp["joint"] * gain).sum(1)),
            )
            costs = {k: ((v - y) ** 2)[:, None] for k, v in odds_now.items()}
            for ref in ("base", "strong"):
                score(rows, d, groups, split, ref, costs, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
