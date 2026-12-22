"""Linarite. Which resource normalization improves win pricing?
Same held margin distribution and raw resources. Fit one addition
at a time. Direct omits supervision on the realized casualty margin.
Curve uses log count ratio and a square-root health ratio. No elapsed
or end time is used. Score both team sizes and first readings.
"""

import numpy as np
import pandas as pd
from linaritecost16 import FILE, context, development, estimate, fit, g, m, read, scopes, targets


def main():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    dead = targets(z)[-1]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    raw = np.c_[z["core"], z["margin"]]
    density = context(z)[1]
    us, hp, kit, them, ohp, okit = z["core"][:, 4:].T
    curve = np.c_[np.log(us / them), np.sqrt(hp) - np.sqrt(ohp)]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = arms[split + "_split"][:, 10:21].astype(float)
        ct = z["u"] >= 5
        mass[ct] = mass[ct, ::-1]
        direct = net[split + "_real"]
        one = np.ones((len(mass), 1))
        pred = dict(base=(mass * estimate(z, cv, delta)).sum(1))
        for key, extra in [
            ("count", density[:, 0]),
            ("health", density[:, 1]),
            ("equipment", density[:, 2]),
            ("alone", density[:, 3]),
            ("density", density),
            ("direct", density),
            ("curve", curve),
            ("full", np.c_[density, curve]),
        ]:
            pred[key] = fit(z, cv, delta, np.c_[raw, extra], mass, one if key != "direct" else one * 0)
        scores = {k: np.c_[(v - z["win"]) ** 2, ((v + direct) / 2 - z["win"]) ** 2] for k, v in pred.items()}
        for scope, i in dict(
            scopes(z), small=np.flatnonzero(us + them <= 5), large=np.flatnonzero(us + them > 5)
        ).items():
            for a, b in [
                ("base", "count"),
                ("base", "health"),
                ("base", "equipment"),
                ("base", "alone"),
                ("base", "density"),
                ("direct", "density"),
                ("density", "full"),
                ("density", "curve"),
            ]:
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "win",
                    split,
                    scope,
                    a + "_vs_" + b,
                    ["win", "blend"],
                    scores[a][i],
                    scores[b][i],
                )
        print(split, {k: v.mean(0).round(6).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "linariteunit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
