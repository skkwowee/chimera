"""Does the value of a near-term casualty change with bodies left?
Estimate the train-only link with actual CT minus T losses. At test
time integrate all 11 options with fixed geometry probabilities.
A margin equaling the opposing count implies elimination in that
branch, not necessarily a win. No rule forces the win probability.
"""

import numpy as np
import pandas as pd
from crocoiteaidarmor16 import designs
from crocoiteaidscore16 import data, g, groups, m, price, truth


def curves(z):
    live = z["live"]
    a, b = live[:, :5].sum(1), live[:, 5:].sum(1)
    clock = (z["t"] - z["start"]) / 6400

    def feat(q, v, key):
        t, c = a[q], b[q]
        cut = ((v >= c).astype(float) - (v <= -t)).astype(float)
        scale = v * 4 / (t + c)
        clocked = v * (clock[q] - 0.4)
        shift = (t - c + v) / (t + c)
        resource = (t - c) / (t + c)
        plus = np.maximum(v, 0) / c + np.minimum(v, 0) / t
        if key == "eliminate":
            return np.c_[4 * v, cut]
        if key == "phase":
            return np.c_[4 * v, clocked, v * resource]
        if key == "ratio":
            return np.c_[4 * v, scale, plus, shift**3]
        if key == "late":
            return np.c_[4 * v, scale, plus, cut, shift**3, clocked, v * resource]
        if key == "counts":
            return np.c_[4 * v, shift, shift**3, np.tanh((t - c + v) / 2)]
        raise ValueError(key)

    return feat


def fit(z, x, win, margin, cv, keys):
    feat = curves(z)
    out = {key: np.zeros((len(x), 11)) for key in keys}
    for tr, te in zip(*cv, strict=True):
        train, standard = m.transform(x, tr)
        test = standard(x[te])
        q = np.flatnonzero(te)
        for key in keys:
            design = feat(tr, margin[tr], key)
            coeff = m.logistic(np.c_[train, design], win[tr], penalty=120)
            offset = test @ coeff[: train.shape[1]]
            for j in range(-5, 6):
                out[key][te, j + 5] = m.expit(offset + feat(q, np.full(len(q), j), key) @ coeff[train.shape[1] :])
    return out


def main():
    d, z, bank = data()
    win = d.win.to_numpy()[z["r"]].astype(float)
    delta = truth(z)[1]
    units = groups(z)
    rows = []
    x = designs(z)["armed"]
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cost, direct = price(x, win, delta, cv)
        allcost = fit(z, x, win, delta, cv, ["eliminate", "phase", "ratio", "late", "counts"])
        allcost["linear"] = cost
        scores = {"direct": direct}
        for tag in ("geometry", "full", "plain"):
            p = bank[split + "_" + tag][:, 10:21]
            for key, val in allcost.items():
                if tag != "geometry" and key not in ("linear", "late", "counts"):
                    continue
                scores[tag + "_" + key] = (p * val).sum(1)
        for scope, (r, reduce) in units.items():
            err = {k: reduce(((p - win) ** 2)[:, None]) for k, p in scores.items()}
            for k, v in err.items():
                if k != "geometry_linear":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "pricing",
                        split,
                        scope,
                        k + "_vs_linear",
                        ["win"],
                        v,
                        err["geometry_linear"],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 6) for k, v in err.items()})
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitebuyprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
