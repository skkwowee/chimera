"""Mimetite. Shrink objective effects in the casualty price.
Hold the core training penalty fixed. Scale standardized new inputs
to vary their effective penalty and remove redundant information.
Use the T perspective for route comparisons, then return to actor
side. Fit training outcomes with actual two-second casualty changes.
At evaluation integrate over all 36 predicted counts.
"""

import numpy as np
import pandas as pd
from mimetiteprice16 import REF, designs, development, g, law, load, m, masks, objective, read, roster


def forms(z, w, core):
    sign = np.where(z["u"] < 5, 1.0, -1.0)
    late = ((w["seconds"] - 70) / 40).clip(0, 1)
    clock = np.c_[sign * w["seconds"] / 100, sign * late, sign * late**3, sign * w["post"], sign * w["timer"] / 10]
    wide = designs(z, w, core)["wide"][:, core.shape[1] :]
    out = dict(base=(wide[:, :0], 1), wide=(wide, 1), shrink=(wide, 0.08), small=(wide, 0.03))
    for name, line, other in (("route", 0, False), ("linear", 1, False), ("other", 0, True)):
        a, b = objective(z, w, line, other)

        def compact(x):
            t = x[:, :5, 0]
            c = x[:, 5:, 0]
            return np.c_[t.max(1), t.sum(1), c.max(1), c.sum(1), x[:, 5:, 1].sum(1)] * sign[:, None]

        f = compact(a)
        out[name] = (np.c_[clock, f], 0.08)
        if name == "route":
            out["motion"] = (np.c_[clock, f, compact(b) - f], 0.08)
            out["only"] = (f, 0.08)
            out["full"] = (np.c_[clock, f], 1)
    return out


def forecast(z, cv, core, arms, mass, delta):
    y = z["win"].astype(float)
    i, j = np.indices((6, 6)).reshape(2, -1)
    indices = np.eye(11)[j - i + 5]
    dist = mass @ indices
    out = {key: np.empty(len(y)) for key in arms}
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(core, tr)
        head = st(core[te])
        for key, (h, scale) in arms.items():
            if h.shape[1]:
                v, sc = m.transform(h, tr)
                x = np.c_[base, v[:, 1:] * scale]
                test = np.c_[head, sc(h[te])[:, 1:] * scale]
            else:
                x, test = base, head
            coef = m.logistic(np.c_[x, 4 * delta[tr]], y[tr], penalty=120)
            p = m.expit((test @ coef[:-1])[:, None] + 4 * np.arange(-5, 6) * coef[-1])
            out[key][te] = (dist[te] * p).sum(1)
    out["blend"] = (out["base"] + out["wide"]) / 2
    return out


def main():
    z, _, bank = read(REF)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    arms = forms(z, w, core)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        mass = law(bank[split + "_full"], z)
        pred = forecast(z, cv, core, arms, mass, b - a)
        scores = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
        print(split, {k: round(float(v.mean()), 7) for k, v in scores.items()}, flush=True)
        for scope, i in masks(z, w, us, them).items():
            for x, y in [("base", k) for k in ("wide", "blend", "shrink", "small", "route", "only")] + [
                ("wide", "shrink"),
                ("full", "route"),
                ("route", "motion"),
                ("linear", "route"),
                ("other", "route"),
                ("route", "only"),
            ]:
                g.summarize(
                    rows, meta.iloc[i], "brier", split, scope, x + "_vs_" + y, ["win"], scores[x][i], scores[y][i]
                )
    pd.DataFrame(rows).to_csv(m.OUT / "mimetitebridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
