"""Test score distributions for both teams, numerical advantage and round win."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelcompare16 import OUT, development, sample, score, units
from crocoiteeuclaseduelmatch16 import FILE
from crocoitephenakitescore16 import PRICE, STATE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(STATE) as st, np.load(PRICE) as pr:
        q, j, s = a["q"], a["j"], a["s"]
        for f in (st, pr):
            np.testing.assert_array_equal(s, f["s"])
        dead = a["dead"].reshape(-1, 2, 5).sum(2)
        alive = a["alive"].reshape(-1, 2, 5).sum(2)
        truth = np.eye(36)[6 * dead[:, 0] + dead[:, 1]]
        margin = (alive[:, 0] - alive[:, 1])[:, None]
        loss, other = np.indices((6, 6)).reshape(2, -1)
        change = other - loss
        lead = margin + change
        actual = margin[:, 0] + dead[:, 1] - dead[:, 0]
        hp = st["hp"]
        delta = (hp[q, j] - hp[q, 0]) @ np.where(np.arange(10) < 5, 1.0, -1.0) / 100
        win = pr["y"][q]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + delta
            value = expit(base[:, None] + change)
            risk = a[key + "risk"]
            groups = units(dict(r=z["r"][s]), q, dict(all=q >= 0, hot=risk[:, 0] >= 0.4, multiple=risk[:, 1] >= 0.1))
            tag = key + "law_"
            costs = {}
            prices = {"base": ((expit(base) - win) ** 2)[:, None]}
            for name in a.files:
                if not name.startswith(tag):
                    continue
                mode = name[len(tag) :]
                p = a[name].reshape(-1, 36).astype(float)
                nll = -(np.log(p.clip(1e-8)) * truth).sum(1)
                advantage = sum(((p * (lead == k)).sum(1) - (actual == k)) ** 2 for k in range(-5, 6))
                t = ((p * (lead > 0)).sum(1) - (actual > 0)) ** 2
                ct = ((p * (lead < 0)).sum(1) - (actual < 0)) ** 2
                costs[mode] = np.c_[((p - truth) ** 2).sum(1), nll, advantage, 0.5 * (t + ct)]
                prices[mode] = (((p * value).sum(1) - win) ** 2)[:, None]
            for ref in ("mix", "strong"):
                score(rows, d, groups, split, ref, costs, ["count", "nll", "margin", "lead"], ref)
            score(rows, d, groups, split, "win", prices, ["win"], "base")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelteam.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
