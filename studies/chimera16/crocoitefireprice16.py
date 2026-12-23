"""Crocoite fire. Price first reports and injuries against counts.
Training combines actual bins. Evaluation integrates predicted reports
and conditional injury mass, independent of margin for the fire path.
"""

import numpy as np
import pandas as pd
from crocoitefirenet16 import FILE, reports
from crocoiteprice16 import coupling, ingredients, predict
from crocoitescore16 import LAW, development, g, labels, local, m, read, scopes


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    target = labels(z, bank)[0]
    x, y, delta = ingredients(z, bank)
    a, h = np.indices((3, 3)).reshape(2, -1)
    simple = np.c_[a > 0, h > 0].astype(float)
    timing = np.c_[simple, a == 1, h == 1, (a == 2) & (h == 1), (a == 1) & (h == 2)]
    rows = []
    with np.load(LAW) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            joint = coupling(f, split, bank)
            mass = joint.sum(2, keepdims=True)
            p = bank[split + "_full"]
            actual = joint @ bank[split + "_conditional"]
            np.testing.assert_allclose(actual.sum(1), bank[split + "_survival"], atol=2e-6)
            arms = dict(
                link=actual,
                free=mass * p[:, None],
                direct=mass * bank[split + "_direct"][:, None],
                mix=(actual + mass * p[:, None]) / 2,
            )
            scores = predict(cv, x, y, delta, target, simple * 0, dict(count=actual))
            scores.update(predict(cv, x, y, delta, target, simple, dict(binary=actual)))
            scores.update(predict(cv, x, y, delta, target, timing, arms))
            shot = reports(z, bank, "full")[0]
            s = bank[split + "_report"]
            scores.update(predict(cv, x, y, delta, shot, timing, dict(shots=mass * s[:, None])))
            features = np.c_[np.repeat(timing, 9, axis=0), np.tile(timing, (9, 1))]
            v = (s[:, :, None] * bank[split + "_given"]).reshape(len(s), 81)
            scores.update(predict(cv, x, y, delta, 9 * shot + target, features, dict(sequence=mass * v[:, None])))
            loss = {k: ((v - y) ** 2)[:, None] for k, v in scores.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()})
            for scope, i in scopes(b, bank).items():
                for name in loss:
                    if name != "sequence":
                        g.summarize(
                            rows,
                            meta.iloc[i],
                            "brier",
                            split,
                            scope,
                            name + "_vs_sequence",
                            ["win"],
                            loss[name][i],
                            loss["sequence"][i],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefireprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
