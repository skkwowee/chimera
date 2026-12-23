"""Which player updates help the round estimate? A bookkeeping
decomposition, not causal credit. Keep observed deaths in every arm."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE as OLD
from crocoiteflashten16 import board, combat, development, g, m, sample
from crocoiteflashvalue16 import clocks, score, units
from crocoitestrideend16 import FILE
from crocoitestrideprice16 import BANK


def main():
    d = development()[0]
    z = sample()
    s, h, x, live, rays = board(z)
    b, r, masks = clocks(z, s, h)
    plan = units(b, r, {k: masks[k] for k in ("all", "later", "last")})
    design = combat(d, z, s, h, x, live, rays)
    y = d.win.to_numpy()[z["r"][s]].astype(float)
    start = np.searchsorted(s, s)
    lead = live[:, :5].sum(1) - live[:, 5:].sum(1)
    change = lead - lead[start]
    role = np.arange(10)
    shooter = role == z["i"][s, None]
    victim = role == z["j"][s, None]
    duel = shooter | victim
    mates = role // 5 == z["j"][s, None] // 5
    rows = []
    with np.load(FILE) as f, np.load(BANK) as bank, np.load(OLD) as old:
        q, u = f["q"], f["u"]
        sign = np.where(role < 5, -1.0, 1.0)

        def build(v):
            a = np.zeros(live.shape)
            a[q, u] = v
            return a

        truth = build(f["y"][:, 1]) @ sign
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            base = bank[split + "_prior"]
            direct = bank[split + "_direct"]
            slope = np.zeros(len(s))
            for train, test in zip(tr[:, s], te[:, s], strict=True):
                mat, _ = m.transform(design, train)
                slope[test] = 4 * m.logistic(np.c_[mat, 4 * truth[train]], y[train], penalty=120)[-1]
            for key, v in (("fixed", f[split + "_full"][:, 0]), ("previous", old[split + "_full"][:, 0])):
                risk = build(v)
                delta = risk - risk[start]
                # Each arm zeros the forecast risk of observed deaths.
                # Vary only the risk refresh for still-live slots.
                pred = dict(prior=base, direct=direct, shrink=bank[split + "_shrink"])
                for name, mask in dict(
                    full=live,
                    duel=duel,
                    outside=~duel,
                    known=~live,
                    victim=victim,
                    shooter=shooter,
                    protect=duel | mates,
                    attack=duel | ~mates,
                ).items():
                    update = change + (delta * (mask | ~live)) @ sign
                    odds = np.exp(slope * update)
                    p = base * odds / (1 - base + base * odds)
                    pred[name] = (p + direct) / 2
                np.testing.assert_allclose(pred["full"], bank[split + "_" + key], atol=1e-7)
                score(rows, d, plan, split, key, {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}, ["win"], "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestridesplit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
