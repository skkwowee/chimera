"""Post hoc recombination of five-second death-count forecasts.

Preserve which side is likelier to take the larger loss from the
first-gun model. Test replacement of total incidence, multiplicity
and loss magnitude with the all-player contact model. Also test an
independently estimated continuation. Keep identity prices fixed.
Results use exploratory development forecasts throughout.
"""

import numpy as np
import pandas as pd
from crestcount16 import NUM, factors, mix, path
from history16 import OUT, development
from order16 import weights
from pressmatch16 import compare
from strandfit16 import SPLITS
from strandgrid16 import targets


def bank(split):
    with np.load(path(split)) as f:
        r, p, q, price = f["r"], f["gun"], f["chain"], f["price"]
    with np.load(OUT / f"cresttail-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(f["old"], p, atol=1e-6)
        tail = f["full"]
    # Guard against a null branch removed by earlier approximations.
    tail = tail * (p > 0)
    tail = tail / tail.sum(1, keepdims=True)
    a = factors(p, q)
    b = factors(p, tail)
    count = mix(a, 7)
    unsigned = mix(a, 15)
    volume = mix(a, 3)
    pooled = (tail + p) * 0.5
    cross = mix([a[0], a[1], b[2], b[3], b[4]], 31)
    cross2 = mix([a[0], a[1], b[2], b[3], a[4]], 15)
    models = dict(
        gun=p,
        chain=q,
        volume=volume,
        count=count,
        unsigned=unsigned,
        half=(p + count) * 0.5,
        tail=tail,
        pooled=pooled,
        cross=cross,
        keep=cross2,
        combined=(p + cross2) * 0.5,
    )
    return r, models, price


def score(split, d, y):
    r, models, price = bank(split)
    frame = d.iloc[r]
    w = weights(frame)
    ix = y[r]
    win = frame.win.to_numpy()
    rows = []

    def scores(p):
        return dict(
            win=(win - (p * price).sum(1)) ** 2,
            counts=1 + (p * p).sum(1) - 2 * p[np.arange(len(p)), ix],
            busy=(p[:, NUM >= 3].sum(1) - (NUM[ix] >= 3)) ** 2,
            net=(p[:, np.arange(36) % 6 > np.arange(36) // 6].sum(1) - (ix % 6 > ix // 6)) ** 2,
        )

    base = scores(models["gun"])
    for key, p in models.items():
        if key == "gun":
            continue
        for task, b in scores(p).items():
            a = base[task]
            vals = compare(frame, np.zeros(len(r)), np.sqrt(a.clip(min=0)), np.sqrt(b.clip(min=0)), w)
            rows.append(dict(split=split, task=task, model=key, **vals))
    np.savez(OUT / f"crestblend-{split}-local.npz", r=r, **{k: (v * price).sum(1) for k, v in models.items()})
    return rows


def main():
    d = development()[0]
    a, b = (targets() > 0).reshape(-1, 2, 5).sum(2).T
    df = pd.DataFrame([row for s in SPLITS for row in score(s, d, 6 * a + b)])
    df.to_csv(OUT / "crestblend.csv", index=False)
    print(
        df.query("task=='win' and (split=='strict' or model in ['count','combined','volume'])")[
            ["split", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
