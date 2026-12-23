"""Exact kill tick. Price the signed two-second gun-loss margin.
A factorized distribution is a working assumption, not a joint simulator."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import integrate
from crocoiteescrowvalue16 import distribution
from crocoiteeuclaseflankprice16 import FILE as PRICE
from crocoiteeuclaseflankprice16 import context, g
from crocoiteeuclaseflankscore16 import DATA, OUT, development, plans, sample, score, units
from crocoiteeuclaseflankteam16 import FILE as TEAM
from crocoiteeuclaseflankten16 import FILE as TEN
from crocoiteeuclaseflankten16 import MODES
from crocoiteeuclaseflankwin16 import losses


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(DATA) as data, np.load(TEN) as f, np.load(TEAM) as a, np.load(PRICE) as c:
        b = dict(data)
        s = b["s"]
        plan, _ = plans(z, b)
        q, p, focus, y = f["q"], f["p"], f["focus"], f["y"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        allies = (p // 5 == b["p"][q] // 5) & ~focus
        actors = units(dict(r=ids), r[q], dict(all=q >= 0, killer=focus, allies=allies, rivals=~(allies | focus)))
        state, pressure, _ = context(z, d, 0, s)
        sign = np.where(np.arange(10) < 5, -1.0, 1.0)

        def pack(v):
            out = np.zeros((len(s), 10))
            out[q, p] = v
            return out

        truth = pack(y) @ sign
        win = b["win"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            bank = {k: f[key + k] for k in MODES}
            reply = a[key + "hit"].sum(1)
            bank["swap"] = bank["hit"].copy()
            bank["swap"][focus] = reply
            actor = {k: ((v - y) ** 2)[:, None] for k, v in bank.items()}
            diff = {k: ((pack(v) @ sign - truth) ** 2)[:, None] for k, v in bank.items()}
            for ref in ("static", "hit"):
                score(rows, d, actors, split, "survival", actor, ["dead"], ref)
                score(rows, d, plan, split, "margin", diff, ["swing"], ref)
            pmf = {k: distribution(pack(v)) for k, v in bank.items()}
            # integrate expects an index in 0..10 and centers it internally.
            for k, mass in pmf.items():
                np.testing.assert_allclose(mass @ np.arange(-5, 6), pack(bank[k]) @ sign, atol=1e-8)
            for name, values in (("state", state), ("pressure", pressure)):
                direct, board = integrate(values, win, (tr[:, s], te[:, s]), truth + 5, 11)
                old, lo, hi = c[key + name].T
                np.testing.assert_allclose(direct, old)
                costs = {k: losses(win, (v * board).sum(1)) for k, v in pmf.items()}
                costs["direct"] = losses(win, direct)
                costs["trade"] = losses(win, lo + reply * (hi - lo))
                costs["motion"] = losses(win, c[key + "motion"][:, 0])
                score(rows, d, plan, split, name, costs, ["win", "nll"], "direct")
                for ref in ("motion", "trade", "static"):
                    score(
                        rows,
                        d,
                        {"all": plan["all"]},
                        split,
                        name,
                        {k: costs[k] for k in (ref, "hit", "cue", "swap")},
                        ["win", "nll"],
                        ref,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflankmargin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
