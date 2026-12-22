"""Aster. Can the pickup forecast explain later plants and round wins?

Exploratory only on 3019 unheld development impacts. Compare matched
logits directly and with four additional training indicators for the
joint pickup timing and survival state. Integrate the four predicted
states plus null on held impacts. Compare against Zinnia Ground, which
also uses the separately trained casualty model. Shift is a frozen
sensitivity adding half the implied path correction to Ground.
"""

import numpy as np
import pandas as pd
from asterscore16 import data, groups, read
from scipy.special import expit
from zinniaground16 import OUT, design, evaluate, features, fit, inputs, intercept, setup, splits


def main():
    z = setup()
    t, b = data()
    np.testing.assert_array_equal(z["r"], t["r"])
    d = z["d"]
    pressure, state, plant, end = inputs(z)
    age, loc, _, _ = features(z)
    base = np.c_[state, age, loc, pressure * z["side"][:, None]]
    masks = groups(t, b)
    ok = ~b["held"] & b["active"]
    i = masks["ground"]
    target = np.where(b["who"] < 5, (b["acquire"] >= 64) * 2 + b["safe"], 4)
    obs = np.eye(5)[target, :4] * 4
    rows = []
    for s in ("strict", "teams", "maps", "clean"):
        tr, te = splits(d, t, s)
        prob = {k: read(t, s, k)[0].sum(1).reshape(len(ok), 4) for k in ("chain", "flat", "still")}
        with np.load(OUT / f"zinniaground-{s}-local.npz") as f:
            np.testing.assert_array_equal(f["e"], t["e"])
            prior = {k: f[k] for k in ("win", "plant", "end")}
        for task, y in (("plant", plant), ("end", end), ("win", d.win.to_numpy()[t["r"]])):
            out = {k: np.zeros(len(ok)) for k in ("direct", *prob)}
            for train, test in zip(tr, te, strict=True):
                u, v = train & ok, test & ok
                x = intercept(design(base, u))
                out["direct"][v] = expit(x[v] @ fit(x[u], y[u].astype(float), 175))
                w = fit(np.c_[x[u], obs[u]], y[u].astype(float), 175)
                none = x[v] @ w[:-4]
                change = expit(none[:, None] + 4 * w[-4:]) - expit(none[:, None])
                for k, m in prob.items():
                    out[k][v] = expit(none) + (m[v] * change).sum(1)
            out["ground"] = prior[task]
            if task == "win":
                out["ground"] = np.where(z["side"] == 1, out["ground"], 1 - out["ground"])
            out["shift"] = (out["ground"] + 0.5 * (out["chain"] - out["direct"])).clip(0, 1)
            for scope in ("ground", "ground_first"):
                i = masks[scope]
                evaluate(
                    rows,
                    s,
                    "pricing",
                    scope,
                    d.iloc[t["r"][i]].reset_index(drop=True),
                    y[i].astype(float),
                    {k: v[i] for k, v in out.items()},
                    [
                        ("direct", "chain"),
                        ("still", "chain"),
                        ("flat", "chain"),
                        ("ground", "chain"),
                        ("ground", "shift"),
                    ],
                    np.ones(len(i)),
                    task=task,
                )
            print(s, task, rows[-10]["gain"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "asterlink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
