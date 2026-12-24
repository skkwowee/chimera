"""Measure incremental Brier at fixed health, range and movement."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import OUT, SPLITS, compare, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with (
        np.load(store("land")) as n,
        np.load(store("ally")) as a,
        np.load(store("assist")) as net,
        np.load(store("aim")) as fit,
    ):
        i = a["i"]
        wall, clear, aim, awake, lock, back = a["view"].T
        y = a["y"][:, 0]
        mult = a["count"] > 1
        group = 2 * i + a["defensive"]
        quiet = np.bincount(group, weights=n["cues"][i, :, a["j"], 0].sum(1))[group] == 0
        focused = np.bincount(group, weights=aim > np.exp(-10 / 10))[group] > 0
        for split in SPLITS:
            k = split + "_"
            pred = {key[len(k) :]: fit[key] for key in fit if key.startswith(k)}
            np.testing.assert_allclose(pred["reverse"], net[k + "sight"][:, 0], atol=1e-6)
            pred["motion"] = net[k + "motion"][:, 0]
            loss = {tag: ((p - y) ** 2)[:, None] for tag, p in pred.items()}
            for name, mask in dict(
                multi=mult, quietTurn=mult & quiet & ~focused, smoke=(wall > clear), flash=awake < 1
            ).items():
                if split == "strict":
                    print(name, mask.sum(), y[mask].sum())
                tests = [
                    ("angle", "motion"),
                    ("wall", "angle"),
                    ("smoke", "wall"),
                    ("flash", "smoke"),
                    ("reverse", "flash"),
                    ("reverse", "angle"),
                    ("reverse", "motion"),
                    ("turn", "reverse"),
                ]
                compare(rows, d, n["r"][i], mask, -1, name, split, loss, tests, ["before"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequiverveil.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
