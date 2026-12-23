"""Round-balanced reliability, extreme mistakes and deletion diagnostics."""

import numpy as np
import pandas as pd
from crocoiteeuclasenovatail16 import FILE, OUT, SPLITS, load, losses


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    series = d.iloc[ids]["series"].to_numpy()
    _, cluster = np.unique(series, return_inverse=True)
    w = 1 / np.bincount(r)[r]
    y = b["win"].astype(float)
    small = b["alive"].reshape(-1, 2, 5).sum(2).min(1) == 1
    rows = []
    with np.load(FILE) as f:
        for split in SPLITS:
            k = split + "_"
            p = {j[len(k) :]: f[j] for j in f if j.startswith(k)}
            a = p["anchor"]
            for name, v in p.items():
                dist = np.minimum(v, 1 - v)
                bad = np.where(y > 0, v, 1 - v) < 0.02
                sharp = dist < 0.02
                errors = []
                for bins in (5, 10, 20):
                    ix = (v * bins).astype(int).clip(0, bins - 1)
                    errors.append(abs(np.bincount(ix, weights=w * (v - y))).sum() / len(ids))
                for j, metric in enumerate(("brier", "log")):
                    delta = losses(y, v)[:, j] - losses(y, a)[:, j]
                    rnd = np.bincount(r, weights=w * delta)
                    sums = np.bincount(cluster, weights=rnd)
                    leave = (rnd.sum() - sums) / (len(ids) - np.bincount(cluster))
                    rows.append(
                        dict(
                            split=split,
                            model=name,
                            metric=metric,
                            n_series=len(sums),
                            mean=rnd.mean(),
                            helped=(sums < 0).sum(),
                            drop_low=leave.min(),
                            drop_high=leave.max(),
                            short=(w * delta * small).sum() / len(ids),
                            open=(w * delta * ~small).sum() / len(ids),
                            tail=(w * delta * (np.minimum(a, 1 - a) < 0.1)).sum() / len(ids),
                            extreme=sharp.sum(),
                            mistakes=bad.sum(),
                            bad_rounds=len(np.unique(r[bad])),
                            bad_mass=w[bad].sum() / len(ids),
                            expected_misses=(w * dist * sharp).sum() / len(ids),
                            ece5=errors[0],
                            ece10=errors[1],
                            ece20=errors[2],
                        )
                    )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasenovastress.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
