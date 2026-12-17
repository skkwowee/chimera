"""Measure whether large original exchange effects predict the sign on fresh seeds."""

import numpy as np
import pandas as pd
from checkbind16 import main as score
from checkinterpret16 import scale
from history16 import OUT
from trail16 import PAIRS


def effects(split, profile):
    bank = np.load(OUT / f"{profile}-{split}-local.npy").mean(0, dtype=float)
    parts = np.load(OUT / f"rebuild-{split}-parts.npz")
    others = parts["tree"] + parts["now"] + parts["early"]
    p = scale((bank[:, :3] + others[:, None, None]) / 4)
    return p[:, :, :1] - p[:, :, 1:]


def main():
    score("replica")
    rows = []
    ct = np.array([i >= 5 for i, j in PAIRS])
    for split in ("teams", "maps"):
        orig = effects(split, "bind")
        fresh = effects(split, "replica")
        for g, label in enumerate(["health", "economy", "resources"]):
            for name, mask in [("T", ~ct), ("CT", ct)]:
                a, b = orig[:, g, mask], fresh[:, g, mask]
                for threshold in (0.0001, 0.001):
                    use = abs(a) >= threshold
                    assert use.any()
                    rows.append(
                        dict(
                            split=split,
                            group=label,
                            side=name,
                            threshold=threshold,
                            pairs=use.sum(),
                            same_sign=(a[use] * b[use] > 0).mean(),
                            mean_original=abs(a[use]).mean(),
                            mean_fresh_aligned=(np.sign(a[use]) * b[use]).mean(),
                        )
                    )
    table = pd.DataFrame(rows)
    assert len(table) == 24 and np.isfinite(table.select_dtypes("number")).all().all()
    table.to_csv(OUT / "persistence.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
