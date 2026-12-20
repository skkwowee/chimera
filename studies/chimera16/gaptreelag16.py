"""Decompose frozen development tree gains by next global shot.

Series resampling retains all scored pairs in the denominator for
contributions. Labels only partition the loss after forecasting.
No shot includes rounds ending before the full three seconds.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    fire = np.load(OUT / "nextfire-local.npy", mmap_mode="r")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    ref = pd.read_csv(OUT / "gaptree.csv").query("model=='forward' and policy=='fixed'")
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gaptree-{split}-local.npz")
        r, e, i, j = [z[key] for key in ("r", "e", "i", "j")]
        assert r.max() < len(d)
        first = np.where(fire[r] > 0, fire[r], 193).min(1)
        t = gun[r, :, :, 0]
        lag = np.where(t > 0, t, 193)
        hit = np.minimum(lag[e, i, j], lag[e, j, i]) <= 192
        state = (z["state"] - hit) ** 2
        forward = (z["forward"] - hit) ** 2
        gain = state - forward
        g = pd.factorize(d.series.iloc[r])[0][e]
        n = g.max() + 1
        boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        den = boot @ np.bincount(g)
        row = ref[ref.split == split].iloc[0]
        assert len(g) == row.pairs
        np.testing.assert_allclose([gain.mean(), forward.mean()], [row.gain, row.brier])
        bands = dict(
            all=first > 0,
            ticks1_31=first < 32,
            ticks32_63=(first >= 32) & (first < 64),
            ticks64_192=(first >= 64) & (first <= 192),
            none=first == 193,
        )
        assert (np.sum(list(bands.values())[1:], axis=0) == 1).all()
        for name, windows in bands.items():
            use = windows[e]
            total = boot @ np.bincount(g, weights=gain * use, minlength=n)
            conditional = total / (boot @ np.bincount(g[use], minlength=n))
            lo, hi = np.quantile(total / den, [0.025, 0.975])
            lower, upper = np.quantile(conditional, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    band=name,
                    windows=windows.sum(),
                    pairs=use.sum(),
                    events=hit[use].sum(),
                    state=state[use].mean(),
                    forward=forward[use].mean(),
                    gain=gain[use].mean(),
                    gain_lo=lower,
                    gain_hi=upper,
                    contribution=gain[use].sum() / len(g),
                    low=lo,
                    high=hi,
                    share=gain[use].sum() / gain.sum(),
                    positive=gain[use & hit].sum() / len(g),
                    negative=gain[use & ~hit].sum() / len(g),
                )
            )
    table = pd.DataFrame(rows)
    np.testing.assert_allclose(table[table.band != "all"].groupby("split").share.sum(), 1)
    table.to_csv(OUT / "gaptreelag.csv", index=False)
    print(table.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
