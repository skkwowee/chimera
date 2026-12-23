"""Same development folds, alternate seeds. Hold the pricing function fixed."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitecontestvalue16 import integrate
from crocoitedenseboard16 import FILE as BOARD
from crocoitedenseboard16 import development, g, sample
from crocoitedenseseed16 import FILE as SEED
from crocoitedenseturn16 import FILE as TURN


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(BOARD) as b, np.load(TURN) as f, np.load(SEED) as bank:
        s, w, p, v, h, y, mat, margin, give, take = [
            b[k] for k in ("s", "w", "p", "v", "h", "y", "pressure", "margin", "give", "take")
        ]
        for k in ("s", "w", "p"):
            np.testing.assert_array_equal(f[k], b[k])
            np.testing.assert_array_equal(bank[k], b[k])
        ids, r = np.unique(z["r"][s], return_inverse=True)
        relief = (w != v) & (b["fresh"][:, 3] > 0)
        plan = units(dict(r=ids), r, dict(all=s >= 0, original=w == v, relief=relief))
        side = (w >= 5).astype(int)
        win = d.win.to_numpy()[z["r"][s]].astype(float)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            probs = {key.removeprefix(split + "_"): f[key][:, 0] for key in f.files if key.startswith(split + "_")}
            score(
                rows,
                d,
                plan,
                split,
                "turn",
                {k: ((a - y[:, 0]) ** 2)[:, None] for k, a in probs.items()},
                ["first"],
                "full",
            )
            direct, prices = integrate(mat, win, (tr[:, s], te[:, s]), margin + 3 * side, 6)
            prices = prices.reshape(len(y), 2, 3)[np.arange(len(y)), side]
            pred = dict(direct=direct)
            for mode in ("full", "bare", "none", "alone", "margin"):
                x = bank[split + "_" + mode]
                pred[mode] = (x * prices).sum(1)
            score(
                rows,
                d,
                plan,
                split,
                "retrain",
                {k: ((a - win) ** 2)[:, None] for k, a in pred.items()},
                ["win"],
                "full",
            )
            if split == "strict":
                pred = b["strict_full"][:, 0]
                j = first(z, s, h, w, pred, relief, 0.6)
                for group in (j[give[j] < take[j]], j[give[j] > take[j]], j[give[j] == take[j]]):
                    for i in group[:2]:
                        print(
                            d.iloc[z["r"][s[i]]][["demo", "round"]].tolist(),
                            z["t"][s[i]] + h[i],
                            w[i],
                            v[i],
                            p[i],
                            pred[i],
                            h[i],
                            give[i],
                            take[i],
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitedenserecheck.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
