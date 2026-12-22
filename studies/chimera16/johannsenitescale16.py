"""Johannsenite. Scale each tactical loss against unit round loss.
Blend averages zero and full supervision. Development only.
"""

import numpy as np
import pandas as pd
from johannsenitenet16 import FILE, development, e, g, m
from johannseniteweight16 import FILE as MORE


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(MORE) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    r = z["r"]
    frame = development()[0].iloc[r].reset_index(drop=True)
    first = e.first_crossing(z, np.ones(len(r)), 0)
    rows = []
    for split in ("strict", "teams", "maps"):
        arms = {key.split("_")[1]: v.astype(float) for key, v in z.items() if key.startswith(split + "_")}
        arms["blend"] = (arms["direct"] + arms["named"]) / 2
        arms["combined"] = (arms["support0"] + arms["support"]) / 2
        for scope, i in (("all", np.arange(len(r))), ("first", first), ("after", np.flatnonzero(z["first"]))):
            for ref, keys in (
                ("direct", ["light", "medium", "blend", "support0", "combined"]),
                ("support0", ["support05", "support25", "support", "combined"]),
                ("named", ["light", "medium"]),
                ("support", ["support05", "support25"]),
            ):
                for key in keys:
                    losses = []
                    for name in (ref, key):
                        p = arms[name][i]
                        loss = (p[:, -1] - z["win"][i]) ** 2
                        if ref in ("named", "support"):
                            loss = np.c_[loss, (1 - p[:, 0:28:7] - (z["y"][i] > 0).astype(float)) ** 2]
                            labels = ["win", "give", "take", "kill", "death"]
                        else:
                            loss = loss[:, None]
                            labels = ["win"]
                        losses.append(loss)
                    g.summarize(rows, frame.iloc[i], "brier", split, scope, ref + "_vs_" + key, labels, *losses)
    pd.DataFrame(rows).to_csv(m.OUT / "johannsenitescale.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
