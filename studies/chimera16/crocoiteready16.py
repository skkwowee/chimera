"""Crocoite. Separate equipment, motion and rotation effects."""

import numpy as np
import pandas as pd
from crocoiteequip16 import FILE
from crocoitescore16 import FILE as OLD
from crocoitescore16 import LAW, development, g, labels, local, m, predictions, read, risks, scopes


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    d = development()[0]
    meta = d.iloc[b["r"]].reset_index(drop=True)
    y = labels(z, bank)[0]
    target = np.eye(9)[y]
    actual = risks(target)
    rows = []
    with np.load(LAW) as f, np.load(OLD) as old:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for k in ("ix", "player", "helper", "rival"):
            np.testing.assert_array_equal(bank[k], old[k])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            pred = predictions(z, bank, f, split)
            pred["prior"] = old[split + "_full"]
            err = {k: np.c_[((p - target) ** 2).sum(1), (risks(p) - actual) ** 2] for k, p in pred.items()}
            print(split, {k: round(float(v[:, 0].mean()), 6) for k, v in err.items()})
            for scope, i in scopes(b, bank).items():
                for a, c in [(k, "full") for k in err if k != "full"] + [("base", "weapons"), ("base", "motion")]:
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "brier",
                        split,
                        scope,
                        a + "_vs_" + c,
                        [
                            "joint",
                            "hurt",
                            "help",
                            "both",
                            "only_help",
                            "only_hurt",
                            "help_early_hurt_late",
                            "hurt_early_help_late",
                        ],
                        err[a][i],
                        err[c][i],
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteready.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
