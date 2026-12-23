"""First crossing, one directed link per round. All scoring is retrospective."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasetopazcue16 import FILE as CUE
from crocoiteeuclasezirconscore16 import ANGLE, NET, OUT, SPLITS, load, outcomes
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    clock = z["t"][b["s"]]
    n = np.arange(len(r))
    i, gun, t, valid, _ = order(b)
    y = outcomes(b)
    with np.load(ANGLE) as a:
        future = a["actual"].reshape(len(r), 50, 4)
    with np.load(CUE) as c:
        filters = {"base": 1, **{k: c[k][..., 5].reshape(len(r), 50) for k in ("joint", "old", "wrong")}}
    rows = []
    series = d.series.to_numpy()[ids][r]
    _, g = np.unique(series, return_inverse=True)
    m = g.max() + 1
    counts = np.random.default_rng(82).multinomial(m, np.ones(m) / m, size=3000)

    def draws(ix):
        return counts @ np.bincount(g[ix], minlength=m)

    with np.load(NET) as f:
        for split in SPLITS:
            for mode in ("strong", "duel", "weak"):
                p = f[split + "_" + mode + "_aux"].reshape(y.shape)
                for gate, v in filters.items():
                    for name, cols in dict(late=[1], danger=[0, 1, 2], incoming=[2]).items():
                        risk = p[:, :, cols].sum(2) * v
                        pick = risk.argmax(1)
                        pred = risk.max(1)
                        truth = y[n, pick]
                        yes = truth[:, cols].any(1)
                        left = pick // 5
                        right = 5 * (1 - left // 5) + pick % 5
                        direct = b["y"][n, left, pick % 5]
                        initial = direct & (i[:, 0] == left) & (t[:, 0] < t[:, 1])
                        trade = initial & valid & (i[:, 1] == right)
                        streak = initial & valid & (gun[:, 1] == right)
                        onset = 8 * (1 + future[n, pick].argmax(1))
                        delay = np.where(truth[:, :2].any(1), onset, b["give"][n, left, pick % 5])
                        for cut in (0.1, 0.15, 0.2) if name == "late" else (0.25, 0.5, 0.75):
                            ix = first(r, clock, pred >= cut, pred)
                            if not len(ix):
                                continue
                            h = ix[yes[ix]]
                            miss = ix[~yes[ix]]
                            deaths = h[direct[h]]
                            assert (delay[h] <= 32).all()
                            denom = draws(ix)
                            lo, hi = np.quantile(draws(h)[denom > 0] / denom[denom > 0], [0.025, 0.975])
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    gate=gate,
                                    target=name,
                                    cut=cut,
                                    n=len(ix),
                                    coverage=len(ix) / len(ids),
                                    hits=len(h),
                                    false=len(miss),
                                    precision=len(h) / len(ix),
                                    low=lo,
                                    high=hi,
                                    mean=pred[ix].mean(),
                                    early=truth[ix, 0].sum(),
                                    late=truth[ix, 1].sum(),
                                    incoming=truth[ix, 2].sum(),
                                    outgoing=truth[ix, 3].sum(),
                                    kill_hits=len(deaths),
                                    kill_misses=direct[miss].sum(),
                                    first=initial[h].sum(),
                                    trade=trade[h].sum(),
                                    streak=streak[h].sum(),
                                    lead=np.median(delay[h]) / 64 if len(h) else np.nan,
                                    death=np.median(b["lag"][deaths, left[deaths]]) / 64 if len(deaths) else np.nan,
                                )
                            )
                            if split == "strict" and mode == "strong" and gate == "base" and cut in (0.15, 0.5):
                                for j in np.r_[h[trade[h]][:1], h[streak[h]][:1], h[~direct[h]][:1], miss[:1]]:
                                    print(
                                        name,
                                        j,
                                        pick[j],
                                        pred[j],
                                        truth[j],
                                        delay[j],
                                        direct[j],
                                        trade[j],
                                        streak[j],
                                        t[j, :2],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasezirconwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
