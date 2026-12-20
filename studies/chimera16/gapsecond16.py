"""Audit one-second pair warnings from frozen development policies.

Success requires damage between predicted opponents in 192 ticks and no
global shot before tick 64. Each policy uses its first crossing per round.
Shared rounds can have different cutoffs and players. All-round success
counts abstentions as zero. Paired uncertainty resamples whole series.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    fire = np.load(OUT / "nextfire-local.npy")
    ref = pd.read_csv(OUT / "gaptimely.csv")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        rounds, first = np.unique(rd, return_index=True)
        secs = f.seconds.to_numpy()
        group = pd.factorize(f.series.iloc[first])[0]
        n = group.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        shot = np.where(fire[r] > 0, fire[r], 193).min(1)
        g = gun[r, :, :, 0]
        t = np.where(g > 0, g, 193)
        delay = np.minimum(t[e, i, j], t[e, j, i])
        start = np.r_[0, np.cumsum(np.bincount(e))[:-1]]
        policies = {}
        for key, level in [("factor", 0.2), ("forward", 0.2), ("damage", 0.3)]:
            p = z[key]
            best = np.lexsort((j, i, -p, e))[start]
            calls = choose(rd, secs, p[best] >= level)
            pick = best[calls]
            assert np.array_equal(e[pick], calls)
            hit = delay[pick] <= 192
            assert (shot[calls][hit] <= delay[pick][hit]).all()
            half = hit & (shot[calls] >= 32)
            good = hit & (shot[calls] >= 64)
            row = ref[(ref.split == split) & (ref.model == key) & (ref.policy == str(level))].iloc[0]
            assert (len(calls), half.sum()) == (row.calls, row.hits)
            a = np.zeros(len(rounds), bool)
            y = a.copy()
            a[rd[calls]] = True
            y[rd[calls]] = good
            when = np.full(len(rounds), -1.0)
            when[rd[calls]] = secs[calls]
            policies[key] = a, y, when
            rows.append(
                dict(
                    split=split,
                    policy=key,
                    level=level,
                    scope="own",
                    rounds=len(rounds),
                    calls=a.sum(),
                    hit_half=half.sum(),
                    hit_second=y.sum(),
                    late=(hit & ~good).sum(),
                    no_hit=(~hit).sum(),
                    precision=y.sum() / a.sum(),
                    yield_rate=y.mean(),
                    shot_s=np.median(shot[calls][good]) / 64,
                    damage_s=np.median(delay[pick][good]) / 64,
                )
            )
        a, y, when = policies["factor"]
        for ctrl in ("forward", "damage"):
            b, v, other = policies[ctrl]
            both = a & b
            for scope, m in dict(all=np.ones(len(rounds), bool), shared=both, same_cut=both & (when == other)).items():
                diff = y[m].astype(int) - v[m]
                gain = w @ np.bincount(group[m], diff, minlength=n) / (w @ np.bincount(group[m], minlength=n))
                lo, hi = np.quantile(gain, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        policy="factor",
                        level=0.2,
                        scope=scope,
                        control=ctrl,
                        rounds=m.sum(),
                        calls=a[m].sum(),
                        control_calls=b[m].sum(),
                        hit_second=y[m].sum(),
                        control_hits=v[m].sum(),
                        won=(diff > 0).sum(),
                        lost=(diff < 0).sum(),
                        earlier=(m & both & (when < other)).sum(),
                        later=(m & both & (when > other)).sum(),
                        gain=diff.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapsecond.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
