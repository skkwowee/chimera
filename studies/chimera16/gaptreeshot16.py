"""Non-overlapping definitions of lead for frozen development alerts.
Fixed calls use the gaplatent cutoffs without applying another threshold.
An earlier outsider is a shooter outside the named pair, not necessarily
an unrelated fight. A named shot may target anyone. Ties do not shorten
lead. All timing counts and medians except explicit miss counts use pair
hits within 3 seconds. No negative windows removed from alert precision.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    ref = pd.read_csv(OUT / "gaptree.csv").set_index(["split", "model", "policy"])
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gaptree-{split}-local.npz")
        r, e, i, j = [z[x] for x in ["r", "e", "i", "j"]]
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        fixed = np.load(OUT / f"gaplatent-{split}-local.npz")["r"]
        fixed_idx = np.searchsorted(r, fixed)
        np.testing.assert_array_equal(r[fixed_idx], fixed)
        g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        g = np.where((g > 0) & (g <= 192), g, 193)
        fire = np.load(OUT / "nextfire-local.npy")[r]
        fire = np.where(fire > 0, fire, 193)
        start = np.r_[0, np.bincount(e).cumsum()[:-1]]
        for key in ["state", "forward", "reverse"]:
            p = z[key]
            top = np.lexsort((j, i, -p, e))[start]
            np.testing.assert_array_equal(e[top], np.arange(len(r)))
            for policy, c in {"fixed": fixed_idx, "0.3": choose(rd, f.seconds.to_numpy(), p[top] >= 0.30)}.items():
                a, b = i[top[c]], j[top[c]]
                damage = np.minimum(g[c, a, b], g[c, b, a])
                hit = damage <= 192
                named = np.minimum(fire[c, a], fire[c, b])
                other = fire[c].copy()
                ix = np.arange(len(c))
                other[ix, a] = 193
                other[ix, b] = 193
                outside = other.min(1)
                first = np.minimum(named, outside)
                assert (named[hit] <= damage[hit]).all()
                assert (len(c), hit.sum(), (hit & (first >= 32)).sum()) == tuple(
                    ref.loc[(split, key, policy), ["calls", "hits", "timely"]]
                )
                for budget in [32, 64]:
                    global_ok = hit & (first >= budget)
                    local_ok = hit & (named >= budget)
                    recovered = local_ok & ~global_ok
                    assert (recovered == (hit & (outside < budget) & (named >= budget))).all()
                    rows.append(
                        dict(
                            split=split,
                            model=key,
                            policy=policy,
                            budget=budget,
                            calls=len(c),
                            hits=hit.sum(),
                            outside_first=(hit & (outside < named)).sum(),
                            tie=(hit & (outside == named)).sum(),
                            global_ok=global_ok.sum(),
                            named_ok=local_ok.sum(),
                            recovered=recovered.sum(),
                            named_too_fast=(hit & ~local_ok).sum(),
                            damage_ok=(hit & (damage >= budget)).sum(),
                            global_precision=global_ok.mean(),
                            named_precision=local_ok.mean(),
                            global_lead=np.median(first[hit]) / 64,
                            named_lead=np.median(named[hit]) / 64,
                            damage_lead=np.median(damage[hit]) / 64,
                            recovered_lead=np.median(named[recovered]) / 64 if recovered.any() else np.nan,
                            misses_early_outside=((~hit) & (outside < budget) & (named >= budget)).sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaptreeshot.csv", index=False)
    print(out.query("model=='forward'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
