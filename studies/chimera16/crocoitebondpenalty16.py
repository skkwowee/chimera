"""Compare direct odds and a signed next-loss mixture on the same inputs
and across a common penalty grid. No hyperparameters fitted on test."""

import numpy as np
import pandas as pd
from crocoitebondrace16 import OUT, clocks, development, features, g, predict, sample, score, target
from crocoitefeedprice16 import context, integrate


def main():
    d = development()[0]
    z = sample()
    s, label, _ = target(z)
    _, pressure, sign = context(z, d, 0, s)
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    plan = clocks(z, s)
    x = features(z, s)("full")
    code = np.array([0, 1, -1, 1, -1, 0])
    signed = (1 + code[label] * sign).astype(int)
    y = np.eye(3)[1 + code[label]]
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cv = tr[:, s], te[:, s]
        full = np.c_[pressure, x]
        forecast = predict(full, y, cv)
        risk = np.where(sign[:, None] > 0, forecast, forecast[:, ::-1])
        baseline = integrate(pressure, win, cv, signed, 3)[0]
        pred = dict(baseline=baseline)
        for penalty in (120, 480, 1920):
            direct, table = integrate(full, win, cv, signed, 3, penalty=penalty)
            mix = (risk * table).sum(1)
            pred[f"direct{penalty}"] = direct
            pred[f"mix{penalty}"] = mix
            score(
                rows,
                d,
                plan,
                split,
                f"paired{penalty}",
                dict(direct=((direct - win) ** 2)[:, None], mix=((mix - win) ** 2)[:, None]),
                ["win"],
                "mix",
            )
        score(
            rows, d, plan, split, "grid", {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}, ["win"], "baseline"
        )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebondpenalty.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
