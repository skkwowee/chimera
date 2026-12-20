"""Paired first .20 warning policies, all eligible development rounds.
No alert counts as zero hits and zero false calls. Series bootstrap samples
the two policies jointly over 16 series. Timing subgroups contribute to
all-round rate changes and are identified after observing both policies.
Each policy is graded against its own three-second outcome window.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    ref = pd.read_csv(OUT / "gapcontext.csv").query("ref=='forward'").set_index(["split", "model"])
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gapcontext-{split}-local.npz")
        keys = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [keys[key] for key in ["r", "e", "i", "j"]]
        np.testing.assert_array_equal(z["forward"], keys["forward"])
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        sec = f.seconds.to_numpy()
        n = rd.max() + 1
        assert n == 772
        series = pd.factorize(f.series.to_numpy()[np.unique(rd, return_index=True)[1]])[0]
        boot = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=10000)
        denominator = boot @ np.bincount(series)
        start = np.r_[0, np.bincount(e).cumsum()[:-1]]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        gun = np.where((gun > 0) & (gun <= 192), gun, 193)
        t = np.minimum(gun[e, i, j], gun[e, j, i])
        fire = np.load(OUT / "nextfire-local.npy")[r]
        shot = np.where(fire > 0, fire, 193).min(1)
        policies = []
        for key in ["pooled", "forward"]:
            p = z[key]
            top = np.lexsort((j, i, -p, e))[start]
            c = choose(rd, sec, p[top] >= 0.2)
            idx = np.full(n, -1)
            idx[rd[c]] = top[c]
            call = idx >= 0
            damage = call & (t[idx] <= 192)
            ok = damage & (shot[e[idx]] >= 32)
            late = damage & ~ok
            assert (call.sum(), ok.sum(), late.sum()) == tuple(ref.loc[(split, key), ["calls", "correct", "late"]])
            policies.append((idx, call, ok, late))
        (a, ca, ya, la), (b, cb, yb, lb) = policies
        both = ca & cb
        dt = sec[e[a]] - sec[e[b]]
        equal = both & (dt == 0)
        same = (i[a] == i[b]) & (j[a] == j[b])
        groups = dict(
            neither=~ca & ~cb,
            added=ca & ~cb,
            lost=~ca & cb,
            same_pair=equal & same,
            changed_pair=equal & ~same,
            earlier=both & (dt < 0),
            later=both & (dt > 0),
        )
        assert (sum(groups.values()) == 1).all()
        for scope, m in dict(all=rd.max() >= np.arange(n), both=both, same_time=equal, **groups).items():
            if not m.any():
                continue
            row = dict(
                split=split,
                scope=scope,
                rounds=m.sum(),
                pooled_calls=ca[m].sum(),
                forward_calls=cb[m].sum(),
                pooled_hits=ya[m].sum(),
                forward_hits=yb[m].sum(),
                gained=(m & ya & ~yb).sum(),
                lost=(m & yb & ~ya).sum(),
                pooled_early=la[m].sum(),
                forward_early=lb[m].sum(),
                same_pair=(m & both & same).sum(),
                median_time_shift=np.median(dt[m & both]) if (m & both).any() else np.nan,
            )
            for metric, u, v in [("coverage", ca, cb), ("hits", ya, yb), ("false", ca & ~ya, cb & ~yb)]:
                delta = (u.astype(int) - v) * m
                by = np.bincount(series, weights=delta)
                lo, hi = np.quantile((boot @ by) / denominator, [0.025, 0.975])
                row.update(
                    {
                        metric + "_gain": delta.mean(),
                        metric + "_low": lo,
                        metric + "_high": hi,
                        metric + "_positive": (by > 0).sum(),
                    }
                )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapwhen.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
