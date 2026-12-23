"""Translate individual forecasts to joint casualties, health swings and winner."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelmatch16 import FILE as MATCH
from crocoiteeuclaseduelmatch16 import propagate
from crocoiteeuclaseexitreview16 import ACTOR, COND, FILE, OUT, development, sample, score, units
from crocoitephenakitescore16 import PRICE, STATE, odds
from scipy.special import expit


def main():
    z = sample()
    d = development()[0]
    rows = []
    with (
        np.load(FILE) as a,
        np.load(STATE) as st,
        np.load(PRICE) as pr,
        np.load(COND) as c,
        np.load(MATCH) as m,
        np.load(ACTOR) as b,
    ):
        t, u, s = a["t"], a["u"], a["s"]
        ix = np.unique(t, return_index=True)[1]
        q, j = a["q"][ix], a["j"][ix]
        for f in (st, pr, m):
            np.testing.assert_array_equal(s, f["s"])
        np.testing.assert_array_equal(4 * q + j, 4 * m["q"] + m["j"])
        n = len(q)
        hp = st["hp"]
        side = np.where(np.arange(10) < 5, 1.0, -1.0)
        delta = (hp[q, j] - hp[q, 0]) @ side / 100
        diff = (hp[q, j + 2] - hp[q, j]) @ side / 100
        mass = hp[q[t], j[t], u] / 100

        def signed(v):
            return np.bincount(t, weights=side[u] * v)

        def aggregate(v):
            x = np.zeros((n, 10))
            x[t, u] = v
            return propagate(x, None, None, None, np.empty((n, 0), bool)).reshape(n, -1).astype(float)

        np.testing.assert_allclose(-signed(mass * a["y"][:, 2]), diff, atol=1e-6)
        truth = aggregate(a["y"][:, 1])
        loss, other = np.indices((6, 6)).reshape(2, -1)
        margin = other - loss
        win = pr["y"][q]
        groups = units(
            dict(r=z["r"][s]), q, dict(all=q >= 0, multiple=np.bincount(t, weights=a["overlap"] >= 2) > 0, first=j == 0)
        )
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            base = odds(pr[key + "combat"])[q] + delta
            laws = dict(matched=m[key + "law_mix"].reshape(n, -1))
            forecasts = dict(zero=diff * 0)
            moves = {}
            for mode in ("full", "mute", "wrong", "solo", "freeze", "stale", "direct", "max", "actor"):
                p = (b if mode == "actor" else a)[key + ("full" if mode == "actor" else mode)]
                laws[mode] = aggregate(p[:, 1])
                forecasts[mode] = -signed(mass * p[:, 2])
                moves[mode + "_balance"] = 0.5 * signed(p[:, 0] - p[:, 1])
            laws["blend"] = (laws["full"] + laws["matched"]) / 2
            forecasts["blend"] = (forecasts["full"] + forecasts["actor"]) / 2
            health = {k: ((v - diff) ** 2)[:, None] for k, v in forecasts.items()}
            score(rows, d, groups, split, "hp", health, ["hp_mse"], "full")
            counts = {k: np.c_[((p - truth) ** 2).sum(1), ((p - truth) @ margin) ** 2] for k, p in laws.items()}
            score(rows, d, groups, split, "team", counts, ["count", "advantage_mse"], "matched")
            p = a[key + "full"]
            cond = c[key + "full"]
            moves.update({k + "_hp": v for k, v in forecasts.items()})
            moves.update(
                exit=signed(p[:, 8]),
                safe=signed(p[:, 5]),
                kill=signed(p[:, 0]),
                exit_cond=signed(p[:, 0] * cond[:, 0]),
                safe_cond=signed(p[:, 0] * (1 - cond[:, 4])),
                health_cond=signed(p[:, 0] * (1 - cond[:, 5]) * mass),
                half=0.5 * forecasts["full"],
                reverse=-forecasts["full"],
            )
            price = {k: expit(base + v) for k, v in moves.items()}
            price.update({k + "_law": (law * expit(base[:, None] + margin)).sum(1) for k, law in laws.items()})
            score(
                rows,
                d,
                groups,
                split,
                "win",
                {k: ((v - win) ** 2)[:, None] for k, v in price.items()},
                ["win"],
                "zero_hp",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitteam.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
