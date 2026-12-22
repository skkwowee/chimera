"""Akaganeite. How much do wounds add beyond deaths in round odds?

Compare two logistic price fits for each team outcome distribution.
Both include state, the count of gun deaths capped at two and the
resulting numbers advantage. Full also receives light-only and
heavy injury flags and further injury accompanying one death.
Average over all 36 branches on held games. No held outcomes enter
the round prediction. One sampled training reading per kill, all
eligible held readings. All estimates on the original killer's
side. Development only. Fixed prediction series intervals.
"""

import numpy as np
import pandas as pd
from akaganeitescore16 import DROP, OUT, STEP, A, B, assess_one, development, gather, injury, label, laws, read, slices
from ferberiteprice16 import CACHE, choose_rows, counts, design, forces, groups, price
from ferberitesurvive16 import SAVE

FILE = CACHE / "akaganeiteprice-odds-local.npz"


def branches(z, full):
    x, ally, enemy = forces(z)
    after = counts((ally - DROP[B]).clip(0), (enemy - DROP[A]).clip(0))
    a = np.c_[DROP[A], DROP[B], A == 5, B == 5, (B >= 3) & (A >= 3)]
    if full:
        a = np.c_[a, A == 1, A == 2, A == 4, B == 1, B == 2, B == 4]
    v = np.broadcast_to(a, (len(x), 36, a.shape[1]))
    return np.concatenate([3.5 * v, 3 * after], 2)


def main():
    z = read()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    x = design(z, d)[0]
    select = choose_rows(z)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    truth = np.eye(36)[idx]
    full = branches(z, True)
    base = branches(z, False)
    rows = []
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        q = laws(z, s)
        old = gather(SAVE, z, s)
        rates = price(z, x, full, truth, select, cv)
        simple = price(z, x, base, truth, select, cv)
        pred = {k: (rates * u).sum(1) for k, u in q.items()}
        for k in ("wound", "direct", "death", "direct_product"):
            pred[k + "_loss"] = (simple * q[k]).sum(1)
        pred.update(ferberite=old["stage"], state=old["state"], prior=old["prior"], first=old["direct_pair"])
        pred["blend"] = (pred["ferberite"] + pred["wound"]) / 2
        pred["opening"] = pred["wound"][z["anchor"]]
        save.update({s + "_" + k: pred[k] for k in ("wound", "direct", "wound_loss", "ferberite", "state", "blend")})
        save[s + "_rates"] = rates
        for dt in STEP:
            for tag, h in slices(z, dt):
                assess_one(rows, z, frame, s, h, tag, "win", z["win"], pred, "wound")
        h = z["dt"] == 16
        print(
            s,
            {
                k: round(float(((v[h] - z["win"][h]) ** 2).mean()), 7)
                for k, v in pred.items()
                if k in ("wound", "direct", "wound_loss", "death", "direct_product", "ferberite", "state", "blend")
            },
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "akaganeiteprice.csv", index=False, float_format="%.9f")
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
