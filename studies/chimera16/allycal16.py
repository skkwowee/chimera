"""Injury-level calibration of candidate race scores, development only.
Group by sampled impact with living helpers. The earliest firearm damage
in +1..32 ticks decides the race across all helpers, ties count as neither.
Max and sum are separate binary proxies, not a joint distribution. Sums
are clipped only for binary Brier and score bands. Concentration means
>=80% of a direction's summed score assigned to a single helper when
there are alternatives. Prior fire means any helper fired in -32..-1.
Fresh also excludes prior damage in either direction and same-tick activity.
Repeated injuries, no causal interpretation or independent confirmation.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from impacthelper16 import candidates


def main():
    d, h, _, _ = development()
    r, j, idx, k, _, hit, lag, prior = candidates(d, h)
    use = r[idx] < len(load_forecasts()[0])
    idx, k, hit, lag, prior = [v[use] for v in (idx, k, hit, lag, prior)]
    e, v = r[idx], j[idx]
    cache = np.load(OUT / "retaliate-local.npz")
    race = cache["race"][e, v, k]
    simultaneous = cache["answer"][e, v, k, 6:].any(1) | (race[:, 3] > 0)
    events, start, counts = np.unique(idx, return_index=True, return_counts=True)
    assert len(events) == 1549 and (np.diff(idx) >= 0).all()
    fired = np.logical_or.reduceat(prior[:, 0] > 0, start)
    fresh = ~np.logical_or.reduceat(prior.any(1) | simultaneous | (race[:, 2] > 0), start)
    multiple_fresh = fresh & (counts > 1)
    a = np.where(hit, lag, 33)
    b = np.where(race[:, 1] > 0, race[:, 1], 33)
    ally = np.minimum.reduceat(a, start)
    incoming = np.minimum.reduceat(b, start)
    assert ((ally < incoming).sum(), (incoming < ally).sum()) == (96, 48)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[e[start]]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"allyduel-{split}-local.npz")
        for key, vals in dict(e=e, idx=idx, k=k).items():
            np.testing.assert_array_equal(z[key], vals)
        p = z["line"]
        np.testing.assert_allclose(p.sum(1), 1)
        for col, label, first, second, ticks in [(1, "ally", ally, incoming, a), (2, "shooter", incoming, ally, b)]:
            y = first < second
            scores = p[:, col]
            total = np.add.reduceat(scores, start)
            peak = np.maximum.reduceat(scores, start)
            share = peak / total
            best = np.lexsort((k, -scores, idx))[start]
            np.testing.assert_array_equal(scores[best], peak)
            correct = y & (ticks[best] == first)
            groups = dict(
                all=counts > 0,
                single=counts == 1,
                multiple=counts > 1,
                concentrated=(counts > 1) & (share >= 0.8),
                spread=(counts > 1) & (share < 0.8),
                prior_fire=fired,
                fresh=fresh,
                multiple_fresh=multiple_fresh,
                other=~(fresh | fired),
                top_prior=prior[best, 0] > 0,
            )
            for method, raw in dict(max=peak, sum=total).items():
                q = raw.clip(0, 1)
                for group, mask in groups.items():
                    for lo, hi in [(0, 2), (0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 2)]:
                        m = mask & (q >= lo) & (q < hi)
                        if not m.any():
                            continue
                        rows.append(
                            dict(
                                split=split,
                                direction=label,
                                method=method,
                                group=group,
                                low=lo,
                                high=hi,
                                calls=m.sum(),
                                rounds=np.unique(rd[m]).size,
                                hits=y[m].sum(),
                                top_correct=correct[m].sum(),
                                opposite=(second[m] < first[m]).sum(),
                                forecast=q[m].mean(),
                                observed=y[m].mean(),
                                bias=(q[m] - y[m]).mean(),
                                brier=((q[m] - y[m]) ** 2).mean(),
                                share=share[m].mean(),
                                raw_mean=raw[m].mean(),
                                over_one=(raw[m] > 1).sum(),
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allycal.csv", index=False)
    print(
        out.query("split=='maps' and ((low==0 and high==2) or (low==.2 and group=='all'))")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
