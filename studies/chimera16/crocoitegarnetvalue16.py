"""Spectator aggregation of personal survival risks. No actor sees
the other players' private state. Compare a matched direct model,
independent casualties and Riposte's exact pair transitions."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, context, distribution, integrate, score, units
from crocoitegarnetjoint16 import BITS
from crocoitegarnetjoint16 import FILE as MASK
from crocoiteirispersonal16 import FILE as SELF
from crocoitepursesite16 import build, g, objective
from crocoiteripostecompare16 import FILE, TABLE, get, price, project


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(FILE) as f, np.load(TABLE) as bank, np.load(SELF) as b, np.load(MASK) as mask:
        v = get(f, 32)
        s = v["s"]
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(a["s"][ix], s)
        np.testing.assert_array_equal(s, b["s"])
        np.testing.assert_array_equal(s, mask["s"])
        _, pressure, _ = context(z, d, 32, s)
        state = np.c_[pressure, x["both"][ix, x["pressure"].shape[1] :], make("full")[ix]]
        y = a["win"][ix]
        q, w = b["q"], b["w"]

        def pack(p):
            out = np.zeros((len(s), 10))
            out[q, w] = p
            return out

        actual = pack(b["y"][:, 0])
        sign = np.where(np.arange(10) < 5, -1, 1)
        margin = 5 + (actual @ sign).astype(int)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids), r, dict(all=s >= 0, first=a["init"][ix], late=a["thin"][ix] <= 2, seen=pack(b["seen"]).any(1))
        )
        truth = (actual @ 2 ** np.arange(10)).astype(int)
        live = mask["live"]
        np.testing.assert_array_equal(actual, mask["y"][:, :, 0])
        idx = np.arange(len(s))
        both = (BITS[:, :5].sum(1) > 0) & (BITS[:, 5:].sum(1) > 0)
        multi = BITS.sum(1) >= 2
        basis = np.eye(11)[5 + (BITS @ sign).astype(int)]

        def independent(p):
            a = p.clip(1e-12, 1 - 1e-12)
            return np.exp(np.log(a) @ BITS.T + np.log1p(-a) @ (1 - BITS).T)

        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            odds = {}
            direct, table = integrate(state, y, (tr[:, s], te[:, s]), margin, 11)
            odds["direct"] = direct
            path = project(v[key + "full"].astype(float), v["feed"])["path"]
            odds["pair"] = price(bank[split][ix], path, bank["illegal"][ix])
            losses = {}

            def evaluate(name, law, losses=losses, odds=odds, table=table):
                law = law / law.sum(1, keepdims=True)
                q = law @ BITS
                assert q[~live].max() < 1e-7
                mass = law @ basis
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-7)
                if name in ("solo", "ind", "iris"):
                    np.testing.assert_allclose(mass, distribution(q), atol=1e-6)
                hit = law[idx, truth]
                losses[name] = np.c_[
                    1 - 2 * hit + (law**2).sum(1),
                    -np.log(hit.clip(1e-12)),
                    ((mass - np.eye(11)[margin]) ** 2).sum(1),
                    ((q - actual) ** 2).sum(1) / live.sum(1),
                    (law @ both - both[truth]) ** 2,
                    (law @ multi - multi[truth]) ** 2,
                ]
                odds[name] = (mass * table).sum(1)
                return q

            for mode in ("joint", "solo", "bare"):
                prob = evaluate(mode, mask[key + mode].astype(float))
                if mode == "joint":
                    evaluate("ind", independent(prob))
            evaluate("iris", independent(pack(b[key + "spectator"][:, 0])))
            score(
                rows, d, plan, split, "counts", losses, ["exact", "nll", "margin", "player", "both", "multi"], "joint"
            )
            costs = {k: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for k, v in odds.items()}
            for ref in ("joint", "pair"):
                score(rows, d, plan, split, "price", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitegarnetvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
