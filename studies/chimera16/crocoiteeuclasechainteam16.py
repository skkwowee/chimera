"""Health attribution, team differential and fixed translations to T-side win odds."""

import numpy as np
import pandas as pd
from crocoiteeuclasechainhealth16 import FILE, GRID, MASS, development, sample
from crocoiteeuclasechainnet16 import FILE as RETURN
from crocoiteeuclasechainscore16 import NET, OUT, PAIR, integrate, normalize, score, units
from crocoitephenakitescore16 import PRICE, STATE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as a,
        np.load(GRID) as b,
        np.load(STATE) as st,
        np.load(PRICE) as pr,
        np.load(MASS) as m,
        np.load(NET) as f,
        np.load(RETURN) as c,
        np.load(PAIR) as p,
    ):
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
        y = m["y"]
        actual = y[:, :, 0].sum(1)

        def signed(v):
            return np.bincount(t, weights=side[u] * v)

        np.testing.assert_allclose(-signed(mass * actual), diff, atol=1e-6)
        win = pr["y"][q]
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, multiple=np.bincount(t, weights=b["overlap"] >= 2) > 0, first=j == 0))
        actors = units(meta, q[t], dict(all=t >= 0, multiple=b["overlap"] >= 2))
        i, h = np.where(b["live"])
        np.testing.assert_array_equal(p["v"], b["v"][i, h])
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + delta
            pp = {k[len(key) :]: a[k] for k in a.files if k.startswith(key)}
            previous = f[key + "full"]
            estimates = {k: x[:, :, 0] for k, x in pp.items()}
            estimates["timed"] = pp["full"][:, :, 1:4].sum(2)
            estimates["mean"] = (estimates["timed"] + estimates["full"]) / 2
            costs = {k: np.c_[((x - y[:, :, 0]) ** 2).sum(1), (x.sum(1) - actual) ** 2] for k, x in estimates.items()}
            score(rows, d, actors, split, "allocation", costs, ["source", "total"], "full")
            est = {k: v.sum(1) for k, v in estimates.items()}
            est["prior"] = previous[:, 2]
            est["blend"] = (est["prior"] + est["full"]) / 2
            score(
                rows,
                d,
                actors,
                split,
                "actor",
                {k: ((v - actual) ** 2)[:, None] for k, v in est.items()},
                ["loss"],
                "prior",
            )
            changes = {k: -signed(mass * v) for k, v in est.items()}
            changes["zero"] = diff * 0
            score(
                rows,
                d,
                groups,
                split,
                "team",
                {k: ((v - diff) ** 2)[:, None] for k, v in changes.items()},
                ["hp"],
                "prior",
            )
            risk = np.zeros((len(t), 5))
            risk[i, h] = p[key + "full"][:, 6]
            reply = integrate(c[key + "full"], normalize(risk)).sum(1)
            kill = previous[:, 0]
            moves = {k: v for k, v in changes.items()}
            moves.update(
                half=0.5 * changes["full"],
                reverse=-changes["full"],
                safe=signed(kill * (1 - reply[:, 4])),
                avoid=signed(kill * (1 - reply[:, 1])),
                trade=-signed(kill * reply[:, 4]),
                earliest=-signed(mass * pp["full"][:, :, 1].sum(1)),
                later=-signed(mass * pp["full"][:, :, 3].sum(1)),
                delay=-signed(mass * pp["full"][:, :, 4].sum(1)),
            )
            moves["combo"] = 0.5 * (moves["full"] + moves["safe"])
            moves["extend"] = moves["full"] - signed(kill * (reply[:, 4] - reply[:, 3]))
            prices = {k: ((expit(base + v) - win) ** 2)[:, None] for k, v in moves.items()}
            score(rows, d, groups, split, "round", prices, ["win"], "zero")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechainteam.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
