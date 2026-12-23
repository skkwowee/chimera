"""Stolzite. Does the clock amplify site control? Compare concentration
and net access at the T-favored region with the less-favored region.
Late features taper to zero before 70s and are absent after planting.
"""

import numpy as np
import pandas as pd
from mimetitefocus16 import FILE, development, estimate, forms, g, law, load, m, masks, read, roster
from mimetiteprice16 import objective
from stolziteprice16 import features


def pressure(z, w, base):
    access = objective(z, w)[0]
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    pre = ~w["post"]
    late = ((w["seconds"] - 70) / 40).clip(0, 1) * pre

    def terms(j):
        a = access[:, :5, j]
        b = access[:, 5:, j]
        return np.c_[a.max(1), a.sum(1) - b.sum(1)] * sign[:, None]

    main = terms(0)
    second = terms(1)
    clock = sign * late
    return dict(
        base=base,
        time=np.c_[base, clock],
        late=np.c_[base, clock, main * late[:, None]],
        other=np.c_[base, clock, second * late[:, None]],
        both=np.c_[base, clock, main * late[:, None], second * late[:, None]],
    )


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    compact = np.c_[core, arms["only"][0]]
    designs = pressure(z, w, features(z, compact)["armor"])
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    code = np.eye(11)[j - i + 5]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_none"], z) @ code
        pred = {k: (mass * estimate(z, cv, x, b - a)).sum(1) for k, x in designs.items()}
        loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
        for scope, ix in masks(z, w, us, them).items():
            for x, y in [("base", k) for k in designs if k != "base"] + [
                ("time", "late"),
                ("other", "late"),
                ("late", "both"),
            ]:
                g.summarize(
                    rows, meta.iloc[ix], "brier", split, scope, x + "_vs_" + y, ["win"], loss[x][ix], loss[y][ix]
                )
    pd.DataFrame(rows).to_csv(m.OUT / "stolzitetime.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
