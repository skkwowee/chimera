"""Global early discharge decomposition of pooled context Brier gain.

Any named shot at ticks 1..31 takes precedence, including mixed windows.
Outside-only means neither named player fires in those ticks. Outcomes
partition losses retrospectively. Bootstrap whole series, keeping every
pair in the contribution denominator. Windows can span multiple strata.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    ref = pd.read_csv(OUT / "gapcontext.csv").query("model=='pooled' and ref=='forward'")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"gapcontext-{split}-local.npz")
        z = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [z[k] for k in ("r", "e", "i", "j")]
        assert r.max() < len(d)
        np.testing.assert_array_equal(z["forward"], p["forward"])
        shot = (fire[r] > 0) & (fire[r] < 32)
        named = shot[e, i] | shot[e, j]
        early = shot.any(1)[e]
        outside = early & ~named
        t = gun[r, :, :, 0]
        lag = np.where(t > 0, t, 193)
        hit = np.minimum(lag[e, i, j], lag[e, j, i]) <= 192
        y = hit & ~early
        old = (p["forward"] - y) ** 2
        new = (p["pooled"] - y) ** 2
        delta = old - new
        line = ref[ref.split == split].iloc[0]
        np.testing.assert_allclose([new.mean(), delta.mean()], [line.brier, line.gain])
        g = pd.factorize(d.series.iloc[r])[0][e]
        n = g.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        den = w @ np.bincount(g)
        groups = dict(named=named, outside_only=outside, no_early=~early)
        assert (np.sum(list(groups.values()), axis=0) == 1).all()
        for name, m in dict(all=e >= 0, **groups).items():
            total = w @ np.bincount(g, weights=m * delta, minlength=n)
            lo, hi = np.quantile(total / den, [0.025, 0.975])
            lower, upper = np.quantile(total / (w @ np.bincount(g[m], minlength=n)), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    group=name,
                    pairs=m.sum(),
                    windows=np.unique(e[m]).size,
                    damage=hit[m].sum(),
                    timely=y[m].sum(),
                    forward_mean=p["forward"][m].mean(),
                    pooled_mean=p["pooled"][m].mean(),
                    forward=old[m].mean(),
                    pooled=new[m].mean(),
                    gain=delta[m].mean(),
                    gain_low=lower,
                    gain_high=upper,
                    contribution=delta[m].sum() / len(e),
                    low=lo,
                    high=hi,
                    share=delta[m].sum() / delta.sum(),
                    damage_contribution=delta[m & hit].sum() / len(e),
                    no_damage_contribution=delta[m & ~hit].sum() / len(e),
                )
            )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out[out.group != "all"].groupby("split").share.sum(), 1)
    out.to_csv(OUT / "gapoutside.csv", index=False)
    print(out.round(8).to_string(index=False))


if __name__ == "__main__":
    main()
