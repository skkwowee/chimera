"""Topaz. Does a better near-term forecast improve the round forecast?

Use Orchid's direct model and weighted regression on residuals fitted
only on training rows. At test time integrate over all 721 outcomes
and add half this correction to the held Chain win forecast. Total
uses which side, if any, takes the first step. Clock adds its timing.
Finish adds the next margin direction and whether the equalizer
falls in response. Hero isolates the current killer's death. Pairs adds named continuation types after a loss.
Exploratory development only. No held predictions enter training.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import design, fit, intercept, observed, panel, predictors
from orchidvalue16 import read as dataset
from rubyprice16 import feature
from scipy.special import expit
from topazfull16 import path
from topazscore16 import OUT, SPLITS, bootstrap, development, load, panels, read, slices, sums, targets
from topazscore16 import observed as outcomes


def main():
    z, _ = load()
    t = targets(z)
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    raw, ctrl = predictors(a)
    observed_events = observed(a)
    truth = feature(z, np.arange(len(z["i"])), np.eye(721, dtype="f")[t["code"][:, 0]])
    selected = ("trade", "other", "repeat", "ally")
    actual = outcomes(z, t, np.arange(len(z["i"])))
    truth["pairs"] = np.c_[truth["finish"].reshape(len(z["i"]), -1), np.column_stack([actual[k] for k in selected])]
    d = development()[0]
    win = z["frame"].win.to_numpy(float)
    sign = a["sign"]
    won = np.where(sign > 0, win, 1 - win)
    rows = []
    for s in SPLITS:
        j, prior, _ = panel(a, *observed_events, raw, ctrl, s)
        bank = {}
        for key in ("link", "separate", "branch", "flat"):
            i, q, _, pair = read(z, s, key, path) if key in ("branch", "flat") else read(z, s, key)
            np.testing.assert_array_equal(j, i)
            bank[key] = feature(z, i, q)
            values = sums(*slices(z, i, pair))
            bank[key]["pairs"] = np.c_[
                bank[key]["finish"].reshape(len(i), -1), np.column_stack([values[k] for k in selected])
            ]
        changes = {(k, name): np.zeros(len(i)) for k in truth for name in bank}
        for tr, te in zip(z["train"][s], z["test"][s], strict=True):
            use = tr & z["active"]
            test = te[i]
            if not test.any():
                continue
            m = intercept(design(ctrl, use))
            x = m[use]
            v = m[i[test]]
            coeff = fit(x, won[use], 180)
            p = expit(x @ coeff)
            q = expit(v @ coeff)
            w = p * (1 - p)
            eye = np.eye(x.shape[1]) * 180
            eye[0, 0] = 0
            matrix = x.T @ (w[:, None] * x) + eye
            for k, law in truth.items():
                y = law[use].reshape(len(x), -1).astype(float)
                scale = y.std(0).clip(0.08)
                y /= scale
                beta = np.linalg.solve(matrix, x.T @ (w[:, None] * y))
                resid = y - x @ beta
                price = np.linalg.solve(
                    resid.T @ (w[:, None] * resid) + 100 * np.eye(y.shape[1]), resid.T @ (won[use] - p)
                )
                for name, est in bank.items():
                    forecast = est[k][test].reshape(len(v), -1) / scale
                    changes[k, name][test] = q * (1 - q) * ((forecast - v @ beta) @ price)
        common = prior["chain"]
        result = {(k, name): (common + 0.5 * sign[i] * val).clip(0.001, 0.999) for (k, name), val in changes.items()}
        for scope, g in panels(z, t, i).items():
            if scope not in ("ahead", "all", "first"):
                continue
            stat = bootstrap(d, z["r"][i[g]])
            for (k, name), model in result.items():
                cases = {"chain": common}
                if k != "total":
                    cases["total"] = result["total", name]
                if k == "pairs":
                    cases["finish"] = result["finish", name]
                if name == "link":
                    for ref in ("separate", "branch", "flat"):
                        cases[ref] = result[k, ref]
                for ref, p in cases.items():
                    a1 = (win[i[g]] - p[g]) ** 2
                    b1 = (win[i[g]] - model[g]) ** 2
                    rows.append(
                        dict(
                            scope=scope,
                            split=s,
                            ref=ref,
                            law=k,
                            model=name,
                            n=len(g),
                            base=a1.mean(),
                            score=b1.mean(),
                            **stat(a1 - b1),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "topazprice.csv", index=False, float_format="%.10f")
    print(table.query("scope=='ahead' and split=='strict' and model=='link' and ref=='chain'").to_string(index=False))


if __name__ == "__main__":
    main()
