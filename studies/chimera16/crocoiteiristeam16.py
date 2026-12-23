"""Spectator aggregation of personal survival risks. No actor sees
the other players' private state. Compare a matched direct model,
independent casualties and Riposte's exact pair transitions."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, context, distribution, integrate, score, units
from crocoiteirispersonal16 import FILE as SELF
from crocoiteirissound16 import FILE as SOUND
from crocoitepursesite16 import build, g, objective
from crocoiteripostecompare16 import FILE, TABLE, get, price, project


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(FILE) as f, np.load(TABLE) as bank, np.load(SELF) as b, np.load(SOUND) as sound:
        v = get(f, 32)
        s = v["s"]
        ix = np.searchsorted(a["s"], s)
        np.testing.assert_array_equal(a["s"][ix], s)
        np.testing.assert_array_equal(s, b["s"])
        np.testing.assert_array_equal(b["u"], sound["u"])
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
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            odds = {}
            direct, table = integrate(state, y, (tr[:, s], te[:, s]), margin, 11)
            odds["direct"] = direct
            path = project(v[key + "full"].astype(float), v["feed"])["path"]
            odds["pair"] = price(bank[split][ix], path, bank["illegal"][ix])
            losses = {}
            for name, model in (
                ("self", b),
                ("vision", b),
                ("spectator", b),
                ("real", sound),
                ("mute", sound),
                ("wrong", sound),
            ):
                p = pack(model[key + name][:, 0])
                mass = distribution(p)
                losses[name] = np.c_[((mass - np.eye(11)[margin]) ** 2).sum(1), (mass @ np.arange(11) - margin) ** 2]
                odds[name] = (mass * table).sum(1)
            score(rows, d, plan, split, "counts", losses, ["margin", "mse"], "real")
            costs = {k: np.c_[(v - y) ** 2, -np.log(np.where(y, v, 1 - v).clip(1e-8))] for k, v in odds.items()}
            for ref in ("real", "direct"):
                score(rows, d, plan, split, "price", costs, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteiristeam.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
