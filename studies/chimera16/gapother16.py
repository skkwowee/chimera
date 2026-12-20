"""Alternative threat on frozen factor .20 calls, development only.
Compare the named pair and highest gaptree forward damage score among
all other pairs at the same cutoff. Both unordered. First between these
two is distinct from first damage anywhere. Equal damage ticks counted
separately. Timely requires no global firearm discharge in ticks +1..31.
These are descriptive groups selected using pre-outcome scores.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    rows = []
    ref = pd.read_csv(OUT / "gaptimely.csv").query("model=='factor' and policy=='0.2'").set_index("split")
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        tree = np.load(OUT / f"gaptree-{split}-local.npz")
        for key in ["r", "e", "i", "j"]:
            np.testing.assert_array_equal(z[key], tree[key])
        r, e, i, j, p = [z[key] for key in ["r", "e", "i", "j", "factor"]]
        q = tree["forward"]
        np.testing.assert_array_equal(q, z["damage"])
        start = np.r_[0, np.bincount(e).cumsum()[:-1]]
        top = np.lexsort((j, i, -p, e))[start]
        alt = q.copy()
        alt[top] = -np.inf
        second = np.lexsort((j, i, -alt, e))[start]
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        c = choose(rd, f.seconds.to_numpy(), p[top] >= 0.2)
        a, b = top[c], second[c]
        assert ((e[a] == c) & (e[b] == c) & (a != b)).all()
        shared = (i[a] == i[b]) | (j[a] == j[b])
        r = r[c]
        gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
        g = np.where((gun > 0) & (gun <= 192), gun, 193)
        first = g.min((1, 2))
        idx = np.arange(len(c))
        x = np.minimum(g[idx, i[a], j[a]], g[idx, j[a], i[a]])
        y = np.minimum(g[idx, i[b], j[b]], g[idx, j[b], i[b]])
        f = np.load(OUT / "nextfire-local.npy")[r]
        fire = np.where(f > 0, f, 193).min(1)
        safe = fire >= 32
        hit = (x <= 192) & safe
        assert (len(c), hit.sum()) == tuple(ref.loc[split, ["calls", "hits"]])
        assert (fire <= first).all()
        ser = d.series.to_numpy()[r]
        for name, m in dict(
            all=c >= 0,
            shared=shared,
            disjoint=~shared,
            shared_T=i[a] == i[b],
            shared_CT=j[a] == j[b],
            shared_stronger=shared & (q[b] > q[a]),
            disjoint_stronger=~shared & (q[b] > q[a]),
            shared_high=shared & (q[b] >= 0.2),
            disjoint_high=~shared & (q[b] >= 0.2),
        ).items():
            if not m.any():
                continue
            rows.append(
                dict(
                    split=split,
                    group=name,
                    calls=m.sum(),
                    series=np.unique(ser[m]).size,
                    score=p[a[m]].mean(),
                    named_damage_score=q[a[m]].mean(),
                    other_damage_score=q[b[m]].mean(),
                    early=(~safe[m]).sum(),
                    named_timely=hit[m].sum(),
                    rate=hit[m].mean(),
                    other_timely=(m & safe & (y <= 192)).sum(),
                    other_timely_only=(m & safe & (y <= 192) & (x > 192)).sum(),
                    named_first=(x[m] < y[m]).sum(),
                    other_first=(y[m] < x[m]).sum(),
                    both=(m & (x <= 192) & (y <= 192)).sum(),
                    tie=(m & (x == y) & (x <= 192)).sum(),
                    neither=(m & (x > 192) & (y > 192)).sum(),
                    named_global_first=(m & (x == first) & (first <= 192)).sum(),
                    other_global_first=(m & (y == first) & (first <= 192)).sum(),
                    timely_named_first=(m & safe & (x < y)).sum(),
                    timely_other_first=(m & safe & (y < x)).sum(),
                )
            )
    out = pd.DataFrame(rows)
    assert (out.named_first + out.other_first + out.tie + out.neither == out.calls).all()
    out.to_csv(OUT / "gapother.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
