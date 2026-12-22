"""Linarite. Does the round clock change the value of a casualty?
Use Roselite Split's two-second margin. Add elapsed time, resource
density and a varying price for an extra death. No final round length,
future plant or realized margin at inference. Short rounds remain.
"""

import numpy as np
import pandas as pd
from roselitefield16 import FILE, targets
from seranditescore16 import development, estimate, g, m, read, scopes


def context(z):
    r, t = z["r"], z["t"]
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        a = np.searchsorted(f["r"] * 10**7 + f["tick"], r * 10**7 + t, side="right") - 1
        np.testing.assert_array_equal(f["r"][a], r)
        elapsed = (t - f["start"][a]) / 64
        planted = t >= f["plant"][a]
    assert (elapsed >= 0).all()
    side, _, _, _, us, hp, kit, them, ohp, okit = z["core"].T
    sign = 2 * side - 1
    stage = np.c_[elapsed / 115, np.maximum(elapsed - 85, 0) / 30, planted] * sign[:, None]
    size = us + them
    small = 1 / size
    density = np.c_[
        small * (us - them), hp / us - ohp / them, kit / us - okit / them, (us == 1).astype(float) - (them == 1)
    ]
    slope = np.c_[small * 4 - 1, (hp + ohp) / size - 0.8, (kit + okit) / size - 0.7, (elapsed - 50) / 65]
    return stage, density, slope, elapsed


def fit(z, cv, delta, core, mass, slope):
    out = np.empty(len(delta))
    for tr, te in zip(*cv, strict=True):
        x, st = m.transform(core, tr)
        b = m.logistic(np.c_[x, 4 * delta[tr, None] * slope[tr]], z["win"][tr].astype(float), penalty=120)
        cut = x.shape[1]
        h = st(core[te]) @ b[:cut]
        beta = 4 * (slope[te] @ b[cut:])
        out[te] = (mass[te] * m.expit(h[:, None] + beta[:, None] * np.arange(-5, 6))).sum(1)
    return out


def main():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    dead = targets(z)[-1]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    delta = (dead * (1 - 2 * ally.astype(int))).sum(1)
    stage, density, slope, elapsed = context(z)
    raw = np.c_[z["core"], z["margin"]]
    assert np.isfinite(density).all()
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = arms[split + "_split"][:, 10:21].astype(float)
        ct = z["u"] >= 5
        mass[ct] = mass[ct, ::-1]
        direct = net[split + "_real"]
        one = np.ones((len(mass), 1))
        pred = dict(base=(mass * estimate(z, cv, delta)).sum(1))
        for key, core, beta in [
            ("time", np.c_[raw, stage], one),
            ("density", np.c_[raw, density], one),
            ("state", np.c_[raw, stage, density], one),
            ("vary", np.c_[raw, stage, density], np.c_[one, slope]),
            ("direct", np.c_[raw, stage, density], one * 0),
        ]:
            pred[key] = fit(z, cv, delta, core, mass, beta)
        scores = {k: np.c_[(v - z["win"]) ** 2, ((v + direct) / 2 - z["win"]) ** 2] for k, v in pred.items()}
        for scope, i in dict(scopes(z), late=np.flatnonzero(elapsed >= 85)).items():
            for a, b in [
                ("base", "time"),
                ("base", "density"),
                ("base", "state"),
                ("base", "vary"),
                ("state", "vary"),
                ("direct", "state"),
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
    pd.DataFrame(rows).to_csv(m.OUT / "linaritecost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
