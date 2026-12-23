"""Crocoite. Does the rival survival model carry through to victory?
Apply the same training-fold round regression to every coupling.
Compare the marginal injury probabilities as well as their timing.
"""

import numpy as np
import pandas as pd
from crocoiteaxis16 import COUNTS, FILE, LAW, codes, distribution
from crocoiteequip16 import FILE as REF
from crocoiteprice16 import ingredients, predict
from crocoitescore16 import development, g, labels, local, m, read, risks, scopes


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y = labels(z, bank)[0]
    target = np.eye(9)[y]
    x, win, delta = ingredients(z, bank)
    a, h = np.indices((3, 3)).reshape(2, -1)
    timing = np.c_[a > 0, h > 0, a == 1, h == 1, (a == 2) & (h == 1), (a == 1) & (h == 2)].astype(float)
    rows = []
    with np.load(LAW) as f, np.load(COUNTS) as counts, np.load(REF) as old:
        for key in ("r", "t", "u"):
            for ref in (f, counts, old):
                np.testing.assert_array_equal(z[key], ref[key])
        for k in ("ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[k], old[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            np.testing.assert_allclose(bank[split + "_team"], old[split + "_weapons"], atol=2e-6)
            joint = distribution(f, counts, split, bank)
            i, j = np.indices((6, 6)).reshape(2, -1)
            mass = np.einsum("nbk,bm->nmk", joint, np.eye(11)[5 + j - i])
            pred = {}
            for key, code in codes().items():
                if split + "_" + key not in bank:
                    continue
                name = split + "_" + key
                pred[key] = (mass @ np.eye(4)[code]) @ bank[name + "cond"]
                np.testing.assert_allclose(pred[key].sum(1), bank[name], atol=2e-6)
                pred[key + "direct"] = mass.sum(2, keepdims=True) * bank[name + "direct"][:, None]
            pred["mix"] = (pred["team"] + pred["duel"] + pred["rescue"]) / 3
            price = predict(cv, x, win, delta, y, timing, pred)
            errors = {}
            for k, v in pred.items():
                p = v.sum(1)
                errors[k] = np.c_[((p - target) ** 2).sum(1), (risks(p) - risks(target)) ** 2, (price[k] - win) ** 2]
            print(split, {k: v.mean(0)[[0, -1]].round(6).tolist() for k, v in errors.items()})
            for scope, ix in scopes(b, bank).items():
                for left, right in [("team", k) for k in errors if k != "team"] + [
                    (k + "direct", k) for k in codes() if k in errors
                ]:
                    g.summarize(
                        rows,
                        meta.iloc[ix],
                        "brier",
                        split,
                        scope,
                        left + "_vs_" + right,
                        [
                            "joint",
                            "hurt",
                            "help",
                            "both",
                            "only_help",
                            "only_hurt",
                            "help_early_hurt_late",
                            "hurt_early_help_late",
                            "win",
                        ],
                        errors[left][ix],
                        errors[right][ix],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitelink.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
