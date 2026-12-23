"""Nest teammate forecasts inside combat refits. Outer test gets the mean
of three inner models. Outer train gets only series-held predictions.
No hidden teammates means zero additional signal for that report."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import BASE, curves, m, setup
from crocoitemapsitenet16 import cohort
from crocoitepivothelp16 import opening
from crocoitepivotscore16 import score
from crocoitepulsevalue16 import updated
from crocoiterescuecal16 import FILE as CAL
from crocoiterescuenet16 import FILE, development, g, sample


def main():
    d = development()[0]
    z = sample()
    b = setup(z)[0]
    use = np.flatnonzero(cohort(z))
    ix = opening(z)[1]
    x = updated(d, z)[use]
    y = d.win.to_numpy()[b["r"]].astype(float)
    sign = np.where(b["j"] < 5, 1.0, -1.0)
    rows = []
    with np.load(FILE) as f, np.load(CAL) as extra, np.load(BASE) as core:
        w = np.searchsorted(use, f["w"])
        np.testing.assert_array_equal(use[w], f["w"])
        n = np.bincount(w, minlength=len(x))
        subset = ix[n[ix] > 0]
        unit = dict(opening=(b["r"][subset], lambda v: v[subset]))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            ref = curves(core, b, split)
            bank = {k: f[split + "_" + k] for k in ("full", "zero", "swap", "noduel")}
            np.testing.assert_array_equal(extra["w"], f["w"])
            direct = {k: extra[split + "_" + k] for k in ("grid", "sequence", "zero")}
            direct["single"] = f[split + "_single"][:, :, 0]
            prior = ref["prior"]
            pred = dict(prior=prior)
            for h, (a, t) in enumerate(zip(tr[:, use], te[:, use], strict=True)):
                base, transform = m.transform(x, a)
                test = transform(x[t])

                def fit(extra, base=base, test=test, a=a, t=t):
                    beta = m.logistic(np.c_[base, extra[a]], y[a], penalty=120)
                    return m.expit(np.c_[test, extra[t]] @ beta)

                raw = fit(np.empty((len(x), 0)))
                np.testing.assert_allclose(raw, ref["linear"][t], atol=1e-6)
                features = {}
                for mode, v in bank.items():
                    assert (v[h, (a | t)[w]] > 0).all()
                    p = np.column_stack([np.bincount(w, weights=col, minlength=len(x)) for col in v[h].T])
                    p[:, 0] /= n.clip(1)
                    features[mode] = p
                p = features["full"]
                designs = dict(
                    count=n[:, None],
                    survival=p[:, [0]],
                    trade=p[:, [1]],
                    both=p[:, :2],
                    access=p[:, [2]],
                    race=p[:, :4],
                    timing=p[:, :7],
                    reply=p[:, [7]],
                    line=p[:, [8]],
                    all=p,
                )
                for k in ("zero", "swap", "noduel"):
                    designs[k] = features[k][:, :4]
                for k, prob in direct.items():
                    designs["access_" + k] = np.bincount(w, weights=prob[h], minlength=len(x))[:, None]
                designs["paths"] = np.c_[p[:, :2], designs["access_grid"], designs["access_sequence"]]
                for name, v in designs.items():
                    signal = 3 * sign[:, None] * v
                    est = fit(signal)
                    pred.setdefault(name, np.zeros(len(x)))[t] = (prior[t] + est - raw).clip(0, 1)
            loss = {k: ((v - y) ** 2)[:, None] for k, v in pred.items()}
            for key in ("prior", "race", "both"):
                score(rows, d, unit, split, key, loss, ["win"], key)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiterescuevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
