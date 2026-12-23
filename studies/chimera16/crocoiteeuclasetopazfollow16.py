"""Follow selected links through the next two gun deaths. Offline only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclasetopazreview16 import ANGLE, CUE, FILE, OUT, PROXY, SPLITS, collect, gates, load
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    ticks = z["t"][b["s"]]
    i, gun, t, valid, tie = order(b)
    with np.load(ANGLE) as f:
        future = f["actual"].reshape(len(r), 50, 4)
        y = f["delayed"].reshape(len(r), 50)
        eligible = f["eligible"].reshape(len(r), 50)
    rows = []
    n = np.arange(len(r))
    series = d.series.to_numpy()[ids][r]
    _, groups = np.unique(series, return_inverse=True)
    m = groups.max() + 1
    counts = np.random.default_rng(821).multinomial(m, np.ones(m) / m, size=3000)
    with np.load(FILE) as a, np.load(PROXY) as f, np.load(CUE) as c:
        for split in SPLITS:
            key = split + "_"
            prior, _ = collect(a, f, key)
            for gate, v in gates(c).items():
                p = prior["strong"] * v * eligible
                pick = p.argmax(1)
                pred = p.max(1)
                victim = pick // 5
                shooter = 5 * (1 - victim // 5) + pick % 5
                direct = b["y"][n, victim, pick % 5]
                initial = direct & (i[:, 0] == victim) & (t[:, 0] < t[:, 1])
                trade = initial & valid & (i[:, 1] == shooter)
                streak = initial & valid & (gun[:, 1] == shooter)
                assert not (trade & streak).any()
                hit = y[n, pick]
                early = future[n, pick, 0]
                for cut in (0.1, 0.15, 0.2):
                    ix = first(r, ticks, pred >= cut, pred)

                    def draws(w):
                        return counts @ np.bincount(groups[w], minlength=m)

                    denom = draws(ix)
                    for name, mask in dict(all=True, late=hit, early=early, none=~(hit | early)).items():
                        j = ix if name == "all" else ix[mask[ix]]
                        if not len(j):
                            continue
                        lo, hi = np.quantile(draws(j)[denom > 0] / denom[denom > 0], [0.025, 0.975])
                        rows.append(
                            dict(
                                split=split,
                                gate=gate,
                                cut=cut,
                                outcome=name,
                                n=len(j),
                                series=len(np.unique(groups[j])),
                                fraction=len(j) / len(ix),
                                low=lo,
                                high=hi,
                                kills=direct[j].sum(),
                                victim_dies=b["y"][j, victim[j]].any(1).sum(),
                                shooter_dies=b["y"][j, shooter[j]].any(1).sum(),
                                pair_first=initial[j].sum(),
                                two_ordered=(valid & initial)[j].sum(),
                                traded=trade[j].sum(),
                                streak=streak[j].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetopazfollow.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
