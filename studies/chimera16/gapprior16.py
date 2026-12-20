"""Fixed gapname warnings. Compare expected correct guesses from two priors.
Uniform ordered live opponents gives equal chance per side and 1/(2*own)
per shooter. Uniform live shooter then uniform living enemy gives equal
chance per shooter. Strict credit requires the gapname target on that call.
First side counts simultaneous shots within one side as that side. Cross
side ties and silence are reported separately. Size is measured at cutoff.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    rows = []
    for split in ["teams", "maps"]:
        z = np.load(OUT / f"gapname-{split}-local.npz")
        r = z["r"]
        size = (h[r, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
        assert size.min() >= 2 and r.max() < len(d)
        t, c = size.T
        fire = np.load(OUT / "nextfire-local.npy")[r]
        fire = np.where(fire > 0, fire, 193)
        first = fire.min(1)
        tf, cf = fire.reshape(-1, 2, 5).min(2).T
        unique = (first <= 192) & ((fire == first[:, None]).sum(1) == 1)
        target = z["target"]
        assert unique[target].all()
        own = np.where(tf < cf, t, c)
        enemy = t + c - own
        small = np.minimum(t, c)
        groups = dict(
            all=r >= 0,
            equal=t == c,
            unequal=t != c,
            T_fewer=t < c,
            CT_fewer=t > c,
            one_gap=abs(t - c) == 1,
            large_gap=abs(t - c) >= 2,
        )
        groups.update({f"T{a}_CT{b}": (t == a) & (c == b) for a, b in np.unique(size, axis=0)})
        for group, m in groups.items():
            side = m & (tf != cf)
            u = m & unique
            q = m & target

            def mean(x, mask):
                return x[mask].mean() if mask.any() else np.nan

            item = dict(
                split=split,
                group=group,
                calls=m.sum(),
                series=d.series.iloc[r[m]].nunique(),
                silent=(m & (first > 192)).sum(),
                cross_tie=(m & (tf == cf) & (first <= 192)).sum(),
                t_first=(m & (tf < cf)).sum(),
                ct_first=(m & (cf < tf)).sum(),
                t_rate=mean(tf < cf, side),
                t_uniform_shooter=mean(t / (t + c), side),
                unique=u.sum(),
                unique_t=(u & (tf < cf)).sum(),
                strict=q.sum(),
                strict_t=(q & (tf < cf)).sum(),
                strict_ct=(q & (cf < tf)).sum(),
            )
            if (t[m] != c[m]).all():
                item.update(
                    smaller_first=(side & (own == small)).sum(),
                    smaller_rate=mean(own == small, side),
                    smaller_prior=mean(small / (t + c), side),
                    strict_smaller=(q & (own == small)).sum(),
                )
            for prior, p in dict(pair=1 / (2 * own), shooter=1 / (t + c)).items():
                item[prior + "_unique_actor"] = p[u].sum()
                item[prior + "_strict_actor"] = p[q].sum()
                item[prior + "_strict_pair"] = (p[q] / enemy[q]).sum()
            np.testing.assert_allclose(item["pair_strict_pair"], (1 / (2 * t[q] * c[q])).sum())
            rows.append(item)
    out = pd.DataFrame(rows)
    assert (out.silent + out.cross_tie + out.t_first + out.ct_first == out.calls).all()
    out.to_csv(OUT / "gapprior.csv", index=False)
    print(out.query("group in ['all','equal','unequal','T_fewer','CT_fewer']").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
