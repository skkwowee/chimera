"""Direction of first opposing firearm damage in the next three seconds.

Require both sides quiet for 32 ticks and at least two living players each.
Compare the higher steps forecast to the lower in each distinct window.
Original top 400 is ranked over all side alerts before restricting to
paired windows. Paired top 400 instead ranks by the maximum after pairing.
A simultaneous first hit by both sides is a tie. No damage and short rounds
remain in absolute rates. Conditional shares and odds exclude ties and no
damage. The clock and personal baselines rank the same selected windows,
splitting tied predictions equally. This is a descriptive association with
damage direction. The model forecasts shooting, not damage or round wins.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n]
    live = (h[:, -1, :, 5] > 0).reshape(n, 2, 5)
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].reshape(n, 2, 5)
    eligible = (live.sum(2) >= 2) & ~shot.any(2)
    r, s = np.where(eligible)
    b = np.flatnonzero(eligible.all(1))
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[b, :, :, 0]
    stop = round_limits(dev)[b]
    assert (gun <= stop[:, None, None]).all()
    ticks = np.where((gun > 0) & (gun <= 192), gun, 193).reshape(len(b), 2, 5, 10).min((2, 3))
    first = ticks.min(1)
    none = first > 192
    tie = (ticks[:, 0] == ticks[:, 1]) & ~none
    known = ticks[:, 0] != ticks[:, 1]
    winner = ticks.argmin(1)
    frame = dev.iloc[b].reset_index(drop=True)
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    order = np.argsort(frame.seconds.to_numpy(), kind="stable")
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"duohazard-{split}-local.npz") as z:
            np.testing.assert_array_equal([r, s], [z["r"], z["side"]])
            scores = {}
            for key in ("steps", "clock", "personal"):
                m = np.zeros((n, 2))
                m[r, s] = z[key]
                scores[key] = m[b]
            original = r[np.argsort(-z["steps"], kind="stable")[:400]]
        p = scores["steps"]
        high = p.argmax(1)
        assert not (p[:, 0] == p[:, 1]).any()
        peak = p.max(1)
        top = np.argsort(-peak, kind="stable")[:400]
        threshold = peak >= 0.2
        ranked = order[threshold[order]]
        earliest = ranked[np.unique(rd[ranked], return_index=True)[1]]
        scopes = dict(
            all=np.arange(len(b)),
            original400=np.flatnonzero(np.isin(b, original)),
            paired400=top,
            p20=np.flatnonzero(threshold),
            first_p20=earliest,
        )
        for scope, ix in scopes.items():
            for selected, flag in dict(all=high >= 0, T=high == 0, CT=high == 1).items():
                a = ix[flag[ix]]
                if not len(a):
                    continue
                k = a[known[a]]
                win = k[high[k] == winner[k]]
                lose = k[high[k] != winner[k]]
                assert len(win) + len(lose) + none[a].sum() + tie[a].sum() == len(a)

                def accuracy(score, k=k):
                    v = score[k]
                    return np.where(v[:, 0] == v[:, 1], 0.5, v.argmax(1) == winner[k]).mean()

                def median(v):
                    return np.median(first[v]) / 64 if len(v) else np.nan

                hit = high[k] == winner[k]
                by = pd.Series(hit.astype(float)).groupby(frame.series.to_numpy()[k]).agg(["sum", "size"]).to_numpy()
                draw = np.random.default_rng(16).integers(0, len(by), size=(4000, len(by)))
                num, den = by[draw].sum(1).T
                lo, hi = np.quantile(num / den, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        higher_side=selected,
                        windows=len(a),
                        rounds=np.unique(rd[a]).size,
                        series=len(by),
                        series_over_half=(by[:, 0] * 2 > by[:, 1]).sum(),
                        short=(stop[a] < 192).sum(),
                        t_high=(high[a] == 0).sum(),
                        higher_mean=peak[a].mean(),
                        lower_mean=p[a].min(1).mean(),
                        higher_first=len(win),
                        lower_first=len(lose),
                        tie=tie[a].sum(),
                        no_hit=none[a].sum(),
                        higher_rate=len(win) / len(a),
                        lower_rate=len(lose) / len(a),
                        directional_share=hit.mean(),
                        lower=lo,
                        upper=hi,
                        odds=len(win) / len(lose) if len(lose) else np.nan,
                        t_first_share=(winner[k] == 0).mean(),
                        clock_share=accuracy(scores["clock"]),
                        personal_share=accuracy(scores["personal"]),
                        higher_median_s=median(win),
                        lower_median_s=median(lose),
                        higher_early=(first[win] < 32).sum(),
                        lower_early=(first[lose] < 32).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "duofirst.csv", index=False)
    print(out.query("higher_side=='all'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
