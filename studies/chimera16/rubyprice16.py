"""Ruby. Does a better near-term forecast improve the round forecast?

Use Orchid's direct model and weighted regression on residuals fitted
only on training rows. At test time integrate over all 721 outcomes
and add half this correction to the held Chain win forecast. Total
uses which side, if any, takes the first step. Clock adds its timing.
Finish adds both later leads and Hero isolates the current killer's
death. Compare different forecasts at the same learned prices.
Exploratory development only. No held predictions enter training.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import design, fit, intercept, observed, panel, predictors
from orchidvalue16 import read as dataset
from rubyscore16 import OUT, SPLITS, bootstrap, development, load, panels, read, targets, unpack
from scipy.special import expit


def feature(z, i, q):
    h = z["i"][i]
    x = unpack(q).sum(3)
    k = np.arange(len(i))
    by = x.reshape(-1, 3, 2, 5, 4).sum(3)
    part = np.stack((by[k, :, h // 5], by[k, :, 1 - h // 5]), 2)
    hero = x[k, :, h]
    return dict(
        total=part.sum((1, 3)), clock=part.sum(3), finish=part, hero=np.concatenate((part, hero[:, :, None]), 2)
    )


def main():
    z, _ = load()
    t = targets(z)
    a = dataset()
    np.testing.assert_array_equal(a["kills"], z["kills"])
    raw, ctrl = predictors(a)
    observed_events = observed(a)
    truth = feature(z, np.arange(len(z["i"])), np.eye(721, dtype="f")[t["code"][:, 0]])
    d = development()[0]
    win = z["frame"].win.to_numpy(float)
    sign = a["sign"]
    won = np.where(sign > 0, win, 1 - win)
    rows = []
    for s in SPLITS:
        j, prior, _ = panel(a, *observed_events, raw, ctrl, s)
        bank = {}
        for key in ("race", "joint", "direct") + (("quiet", "still", "peer") if s == "strict" else ()):
            i, q, _ = read(z, s, key)
            np.testing.assert_array_equal(j, i)
            bank[key] = feature(z, i, q)
        bank["avg"] = {k: np.mean([bank[b][k] for b in ("race", "joint", "direct")], 0) for k in truth}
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
            if scope not in ("even", "all", "first"):
                continue
            stat = bootstrap(d, z["r"][i[g]])
            for (k, name), model in result.items():
                cases = {"chain": common}
                if k != "total":
                    cases["total"] = result["total", name]
                if name == "avg":
                    cases["direct"] = result[k, "direct"]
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
    table.to_csv(OUT / "rubyprice.csv", index=False, float_format="%.10f")
    print(table.query("scope=='even' and split=='strict' and model=='avg' and ref=='chain'").to_string(index=False))


if __name__ == "__main__":
    main()
