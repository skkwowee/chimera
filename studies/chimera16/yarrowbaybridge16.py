"""Yarrowbay. Change the horizon of the injury-to-objective model.

Price three-second loss counts and 15-second transitions in legal
training data. Loss means first personal opposing firearm death, or
gun kill first then death by any means. Provisionally treat forecasts
as independent across actors. No true intermediate event is available
at inference. Compare Willowfin and moving endpoints (Xylia), and
different paths through the first two injury participants and others.

Exploratory, after inspection of the 2s primary. Keep the equal blend
with Objective and also show predetermined sensitivity weights of 75%
and 100% on the two-second and three-second models. The three-second
method changes the label definition and architecture as well as timing.
This is not a test of extra lead. Use the same development folds.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from willowfinbridge16 import expectation, loss
from xyliascore16 import BANK, original, outside, read
from yarrowbayvalue16 import (
    OUT,
    count_grid,
    counts,
    design,
    evaluate,
    first,
    fit,
    folds,
    inputs,
    intercept,
    offset,
    setup,
    splits,
)


def prices(z, s, features, lost):
    pressure, state, plant, end = features
    d, r, t = z["d"], z["r"], z["t"]
    y = z["y"]
    observed = counts(z["count"], lost[:, :5].sum(1), lost[:, 5:].sum(1))
    a, b = splits(d, t, s)
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    outputs = np.full((4, len(r), 36), np.nan)
    for j, (tr, te) in enumerate(zip(train, test, strict=True)):
        if s == "clean":
            ids = z["codes"]
            tr = tr & (z["overlap"][np.unique(ids[te])].max(0)[ids] == 0)
        u, v = a[j], b[j]
        np.testing.assert_array_equal(tr[r], u)
        np.testing.assert_array_equal(te[r], v)
        prior = offset(z, tr, False)
        x = intercept(design(pressure, u))
        g = intercept(design(state, u))
        grid = count_grid(z["count"][v])

        def head(label, mask, win=True, u=u, v=v, x=x, g=g, prior=prior, grid=grid):
            keep = mask & u
            matrix = x if win else g
            pre = prior if win else np.zeros(len(r))
            term = observed[keep]
            if not win:
                term = np.c_[term[:, :6] * z["side"][keep, None], term[:, 6:]]
            coef = fit(np.c_[matrix[keep], term], label[keep].astype(float), 300, pre[keep])
            term = coef[-8:]
            base = (pre[v] + matrix[v] @ coef[:-8])[:, None]
            shift = grid @ term if win else (grid[:, :, :6] @ term[:6]) * z["side"][v, None] + grid[:, :, 6:] @ term[6:]
            return expit(base + shift)

        p = head(plant, True, False)
        q = (1 - p) * head(end, ~plant, False)
        branch = p * head(y, plant) + q * head(y, end) + (1 - p - q) * head(y, ~(plant | end))
        outputs[:, v] = np.stack([branch, p, q, head(y, True)])
    assert np.isfinite(outputs).all()
    return outputs


def main():
    z = setup()
    features = inputs(z)
    t = z["t"]
    with np.load(BANK) as f:
        role = f["role"]
        lost = (role < 5) | ((role >= 5) & (role < 10) & (f["fate"] > 0))
    frame = z["d"].iloc[t["r"]].reset_index(drop=True)
    away = outside(t)
    ids = np.arange(len(frame))
    scopes = dict(all=ids, first=first(t["r"], t["clock"], -ids), late=ids[z["clock"] >= 90])
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        branch, plant, end, count = prices(z, s, features, lost)
        with np.load(OUT / f"yarrowbayvalue-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            obj = f["objective"]
            w = {"two": f["branch"], "half": f["half"]}
            plant2, end2 = f["plant"], f["end"]
        a = loss(original(t, s, "branch"))
        b = loss(read(t, s, "both"))
        risk = {"three": b, "prior": a, "outside": np.where(away, b, a), "pair": np.where(away, a, b)}
        w.update({k: 0.5 * (obj + expectation(v, branch)) for k, v in risk.items()})
        w["count"] = 0.5 * (obj + expectation(b, count))
        w["average"] = 0.5 * (w["two"] + w["three"])
        for key in ("two", "three", "average"):
            w[key + "75"] = 1.5 * w[key] - 0.5 * obj
            w[key + "100"] = 2 * w[key] - obj
        assert all(((v >= 0) & (v <= 1)).all() for v in w.values())
        np.savez(OUT / f"yarrowbaybridge-{s}-local.npz", e=t["e"], **w)
        for scope, j in scopes.items():
            for name, y, p in [
                ("win", z["y"], w),
                ("plant15", features[2], dict(two=plant2, three=expectation(b, plant), prior=expectation(a, plant))),
                ("end15", features[3], dict(two=end2, three=expectation(b, end), prior=expectation(a, end))),
            ]:
                tests = [("two", "three"), ("prior", "three")]
                if name == "win":
                    tests.extend(
                        [
                            ("count", "three"),
                            ("prior", "outside"),
                            ("prior", "pair"),
                            ("two", "average"),
                            ("two", "two75"),
                            ("two", "two100"),
                            ("three", "three75"),
                            ("three", "three100"),
                            ("two", "average75"),
                            ("two", "average100"),
                            ("half", "average100"),
                        ]
                    )
                evaluate(
                    rows,
                    s,
                    "bridge",
                    scope,
                    frame.iloc[j].reset_index(drop=True),
                    y[j].astype(float),
                    {k: v[j] for k, v in p.items()},
                    tests,
                    np.ones(len(j)),
                    task=name,
                )
        print(s, {k: float(np.mean((z["y"] - v) ** 2)) for k, v in w.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "yarrowbaybridge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
