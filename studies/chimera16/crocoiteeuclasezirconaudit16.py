"""Describe the support for reciprocal damage labels and shared camera turns."""

import numpy as np
import pandas as pd
from crocoiteeuclasezirconscore16 import ANGLE, CUE, OUT, load, outcomes


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    series = d.series.to_numpy()[ids][r]
    y = outcomes(b)
    with np.load(ANGLE) as a:
        eligible = a["eligible"]
    hit = y[..., 2:].any(-1).reshape(eligible.shape)
    reverse = hit.reshape(-1, 2, 5, 5)[:, ::-1].swapaxes(2, 3).reshape(hit.shape)
    tied = b["give"] == b["take"]
    lag = np.minimum(b["give"], b["take"])
    j = (1 - np.arange(10)[:, None] // 5) * 5 + np.arange(5)
    lethal = lag == np.minimum(b["lag"][:, :, None], b["lag"][:, j])
    groups = dict(
        eligible=eligible,
        damage=hit,
        paired=hit & reverse,
        singleton=hit & ~reverse,
        tie=hit & tied,
        flip=hit & reverse & ~tied,
        death=hit & lethal,
    )
    rows = []

    def record(source, band, name, mask):
        ix = mask.reshape(len(r), 50)
        denom = ix.sum()
        hitrows = ix.any(1)
        counts = y[ix].sum(0)
        death = b["y"].reshape(ix.shape)[ix]
        rows.append(
            dict(
                source=source,
                band=band,
                name=name,
                links=denom,
                landmarks=hitrows.sum(),
                rounds=len(np.unique(r[hitrows])),
                series=len(np.unique(series[hitrows])),
                early=counts[0],
                late=counts[1],
                incoming=counts[2],
                outgoing=counts[3],
                danger=counts[:3].sum(),
                direct_kills=death.sum(),
            )
        )

    for name, mask in groups.items():
        record("labels", "all", name, mask)
    with np.load(CUE) as f:
        other = f["different"][..., 4] > 0.03
        for mode in ("same", "move", "old", "wrong", "free", "step", "shot", "sight", "damage"):
            x = f[mode]
            shared = x[..., 4] > 0.03
            for band, valid in dict(
                all=eligible, away=eligible & (x[..., 1] > 0), covered=eligible & (x[..., 0] > 0)
            ).items():
                record(mode, band, "shared", valid & shared)
                record(mode, band, "rest", valid & ~shared)
                if mode == "same":
                    for name, v in dict(
                        same_only=shared & ~other, different_only=other & ~shared, both=shared & other
                    ).items():
                        record(mode, band, name, valid & v)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezirconaudit.csv", index=False)


if __name__ == "__main__":
    main()
