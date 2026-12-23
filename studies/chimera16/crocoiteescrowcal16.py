"""Compare joint and conditional forecasts. Evaluate calibration at a
fixed raw first crossing. Corrections never change who gets selected."""

import numpy as np
import pandas as pd
from crocoiteescrownest16 import FILE, development, first, g, read, sample
from crocoiteonairpair16 import OUT, score, units


def main():
    a = read()
    z = sample()
    d = development()[0]
    r, h, v, i, y = [a[k] for k in ("r", "h", "v", "i", "y")]
    ids, rid = np.unique(z["r"][r], return_inverse=True)
    line = z["view"][r, np.searchsorted(z["hs"], h), v, i]
    masks = dict(all=r >= 0, onset=h == 0, choice=a["choice"], line=line, screen=~line)
    target = y[:, 2]
    rows = []
    with np.load(FILE) as f:
        for key in ("r", "h", "v"):
            np.testing.assert_array_equal(a[key], f[key])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            full = a[split + "_full"][:, 2].astype(float)
            bank = {k: f[split + "_" + k].astype(float) for k in ("loss", "kill")}
            bank["mean"] = (bank["loss"] + bank["kill"] + full) / 3
            bank["full"] = full
            plan = units(dict(r=ids), rid, masks)
            score(
                rows,
                d,
                plan,
                split,
                "factor",
                {k: ((p - target) ** 2)[:, None] for k, p in bank.items()},
                ["trade"],
                "full",
            )
            for n, cut in enumerate(f["cuts"]):
                j = first(a, z, full, r >= 0, cut)
                assert len(j) == len(np.unique(rid[j]))
                p = full[j]
                alpha = f[split + "_shift"][n, j]
                q = p * np.exp(alpha) / (1 - p + p * np.exp(alpha))
                data = dict(raw=p, adjusted=q)
                plan = units(dict(r=ids), rid[j], {k: m[j] for k, m in masks.items()})
                label = str(round(100 * cut))
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "gap" + label,
                    dict(observed=target[j, None], raw=p[:, None], adjusted=q[:, None]),
                    ["trade"],
                    "observed",
                )
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "risk" + label,
                    {k: ((w - target[j]) ** 2)[:, None] for k, w in data.items()},
                    ["trade"],
                    "adjusted",
                )
                rows.append(
                    dict(
                        panel="size",
                        split=split,
                        scope="all",
                        cut=cut,
                        n=len(j),
                        training=np.median(f[split + "_size"][n, j]),
                        smallest=f[split + "_size"][n, j].min(),
                        shift=np.median(alpha),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteescrowcal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
