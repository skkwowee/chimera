"""Compare clipped directional sums at fixed first-crossing cutoffs (.60).
Same tick and outcome for both scores. Tied first damage qualifies. Forward
selection is primary, state selection a symmetric check. Same-tick subsets
require no later information. Positive gain favors forward. Percentile
intervals resample held development series jointly at fixed predictions.
Positive mass shares describe only series with positive net contributions.
ECE uses ten fixed bins. Selection-conditional, not a general policy gain.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    ref = pd.read_csv(OUT / "gapalert.csv").query("level==.60").set_index(["split", "model"])
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        tick = gun[r, :, :, 0]
        hit = ((tick > 0) & (tick <= 192)).any((1, 2))
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        raw = np.column_stack([z[key].sum(1) for key in ["forward", "state"]])
        p = raw.clip(0, 1)
        for j, model in enumerate(["forward", "state"]):
            ix = choose(rd, f.seconds.to_numpy(), p[:, j] >= 0.60)
            assert (len(ix), hit[ix].sum()) == tuple(ref.loc[(split, model), ["calls", "hits"]])
            np.testing.assert_allclose(np.mean((p[ix, j] - hit[ix]) ** 2), ref.loc[(split, model), "brier"])
            for scope, m in dict(
                all=ix >= 0,
                both=p[ix, 1 - j] >= 0.60,
                exclusive=p[ix, 1 - j] < 0.60,
                over_one=raw[ix, j] > 1,
                uncapped=raw[ix, j] <= 1,
            ).items():
                a = ix[m]
                s = p[a]
                y = hit[a]
                loss = (s - y[:, None]) ** 2
                diff = loss[:, 1] - loss[:, 0]
                names, group = np.unique(f.series.to_numpy()[a], return_inverse=True)
                n = len(names)
                draws = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=10000)
                size = np.bincount(group)
                mass = np.bincount(group, weights=diff)
                order = np.argsort(-mass)
                pos = np.maximum(mass[order], 0)
                share = pos / pos.sum() if pos.sum() > 0 else np.full(n, np.nan)
                drop = (mass.sum() - mass) / (size.sum() - size)
                cum = mass.sum() - mass[order].cumsum()[:-1]

                def bounds(x, draws=draws, group=group, size=size):
                    return np.quantile((draws @ np.bincount(group, weights=x)) / (draws @ size), [0.025, 0.975])

                low, high = bounds(diff)
                item = dict(
                    split=split,
                    selected=model,
                    scope=scope,
                    calls=len(a),
                    hits=y.sum(),
                    rate=y.mean(),
                    series=n,
                    improved=(mass > 0).sum(),
                    gain=diff.mean(),
                    low=low,
                    high=high,
                    equal_series=np.mean(mass / size),
                    max_size=size.max(),
                    best_positive_share=share[0],
                    top3_positive_share=share[:3].sum(),
                    drop_low=drop.min(),
                    drop_high=drop.max(),
                    drop_best_two=cum[1] / size[order[2:]].sum(),
                    remove_to_erase=0
                    if mass.sum() <= 0
                    else (np.where(cum <= 0)[0][0] + 1 if (cum <= 0).any() else np.nan),
                )
                for k, label in enumerate(["forward", "state"]):
                    err = s[:, k] - y
                    bins = np.minimum((s[:, k] * 10).astype(int), 9)
                    lo, hi = bounds(err)
                    item.update(
                        {
                            label + "_" + name: value
                            for name, value in dict(
                                brier=loss[:, k].mean(),
                                mean=s[:, k].mean(),
                                bias=err.mean(),
                                bias_low=lo,
                                bias_high=hi,
                                ece=np.abs(np.bincount(bins, weights=err)).sum() / len(a),
                                above_one=(raw[a, k] > 1).sum(),
                            ).items()
                        }
                    )
                rows.append(item)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapcallsplit.csv", index=False)
    print(out.query("scope=='all' or selected=='forward'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
