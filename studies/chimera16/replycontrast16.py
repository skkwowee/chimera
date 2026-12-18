"""Paired tests for cross-fitted duel supervision and frozen route forecast changes."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, score, weights


def main():
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"replynet-{split}-local.npz")
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for control in ("state", "winner", "peer"):
            for name, before, after in [
                ("direct", p[control], p["joint"]),
                ("route", ref, (ref + 0.25 * (p["joint"] - p[control])).clip(0, 1)),
            ]:
                a = (before - y) ** 2
                b = (after - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        test=name,
                        control=control,
                        baseline=w @ a,
                        brier=w @ b,
                        ece=score(after, y, w)["ece"],
                        **interval(dev, w, a - b),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "replycontrast.csv", index=False)


if __name__ == "__main__":
    main()
