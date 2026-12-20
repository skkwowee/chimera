"""Decompose held-map return-first Brier gains by outcome time.

All spaced, nonlethal development impacts contribute, including no further
duel damage. Original duel only, victim must beat the shooter's next hit
strictly. Lag bands describe labels, never forecast inputs or call filters.
Contributions use the full survivor denominator. Series resampling keeps
the same denominator convention. Fast hits can reflect ongoing fire.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    z = np.load(OUT / "alltrain-local.npz")
    pred = np.load(OUT / "allcompete-maps-local.npz")
    use = pred["keep"] & (np.load(OUT / "allseverity-local.npy")[pred["ev"], 0] > 0)
    ev = pred["ev"][use]
    r = z["r"][ev]
    assert ((r >= 0) & (r < len(d))).all()
    j = z["j"][ev]
    back = z["reply"][ev, j]
    again = z["incoming"][ev, j]
    y = back < again
    lag = np.minimum(back, again)
    assert ((lag >= 1) & (lag <= 33)).all()
    ref = pred["return_first_impact"][use]
    aim = pred["return_first_aim"][use]
    err0 = (ref - y) ** 2
    err1 = (aim - y) ** 2
    gain = err0 - err1
    base = (
        pd.read_csv(OUT / "allcompete.csv")
        .query("split=='maps' and target=='return_first' and subset=='survived' and model=='aim'")
        .iloc[0]
    )
    assert (len(y), y.sum(), (aim >= 0.4).sum(), ((aim >= 0.4) & y).sum()) == (
        base.n,
        base.events,
        base.calls40,
        base.correct40,
    )
    np.testing.assert_allclose([err1.mean(), gain.mean()], [base.brier, base.gain])
    g = pd.factorize(d.series.to_numpy()[r])[0]
    n = g.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    denom = boot @ np.bincount(g)
    rows = []
    bands = dict(all=lag > 0, fast=lag <= 6, slow=(lag > 6) & (lag <= 32), none=lag == 33)
    assert (np.sum(list(bands.values())[1:], axis=0) == 1).all()
    for band, m in bands.items():
        for name, outcome in dict(
            all=lag > 0, victim_first=y, shooter_first=again < back, tied=(again == back) & (lag < 33)
        ).items():
            f = m & outcome
            if not f.any():
                continue
            draw = boot @ np.bincount(g, weights=gain * f, minlength=n) / denom
            lo, hi = np.quantile(draw, [0.025, 0.975])
            rows.append(
                dict(
                    band=band,
                    outcome=name,
                    n=f.sum(),
                    events=y[f].sum(),
                    impact_brier=err0[f].mean(),
                    aim_brier=err1[f].mean(),
                    gain=gain[f].mean(),
                    contribution=gain[f].sum() / len(y),
                    low=lo,
                    high=hi,
                    fraction=gain[f].sum() / gain.sum(),
                    impact_calls40=(ref[f] >= 0.4).sum(),
                    impact_hits40=((ref[f] >= 0.4) & y[f]).sum(),
                    aim_calls40=(aim[f] >= 0.4).sum(),
                    aim_hits40=((aim[f] >= 0.4) & y[f]).sum(),
                    new_hits40=((aim[f] >= 0.4) & (ref[f] < 0.4) & y[f]).sum(),
                    lost_hits40=((aim[f] < 0.4) & (ref[f] >= 0.4) & y[f]).sum(),
                )
            )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out.query("band!='all' and outcome=='all'").contribution.sum(), gain.mean())
    out.to_csv(OUT / "alltiming.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
