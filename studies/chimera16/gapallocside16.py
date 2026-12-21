"""Which side gets the first opposing kill over the next three seconds?

Calculate scores before seeing events on all scored development windows.
Only then condition on a unique first qualifying kill. No probability of
a kill occurring is estimated. First_untraded skips traded kills. Also
show first kills restricted retrospectively to untraded ones. No credit
for same-tick multiple qualifying kills, even by the same side. All kill
causes count. Early round end can preclude a trade. Alive, HP and equipment
are raw T shares, not fitted controls. Bootstrap series on paired windows.
"""

import numpy as np
import pandas as pd
from gapallocation16 import pairing
from gapconsequence16 import labels
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    x = development()[1][: len(d), -1]
    live = x[:, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    assert count.min() > 0

    def fraction(v):
        team = (v * live).reshape(-1, 2, 5).sum(2)
        return np.divide(team[:, 0], team.sum(1), out=np.full(len(x), 0.5), where=team.sum(1) > 0)

    state = dict(neutral=np.full(len(x), 0.5), alive=fraction(live), hp=fraction(x[:, :, 5]), gear=fraction(x[:, :, 7]))
    series = pd.factorize(d.series)[0]
    n = series.max() + 1
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        r, i, j, p, options = pairing(split)
        z = np.load(OUT / f"gapreadyfirst-{split}-local.npz")
        for key, arr in dict(r=r, i=i, j=j + 5).items():
            np.testing.assert_array_equal(z[key], arr)
        side = z["history"]
        forecasts = {key: np.bincount(r, weights=weight * side) for key, weight in options.items()}
        forecasts.update(state)
        assert all(np.isfinite(v).all() and len(v) == len(d) for v in forecasts.values())
        y, traded, lag = labels(r, i, j + 5, live)
        start = np.r_[0, np.cumsum(np.bincount(r))[:-1]]
        for task in ("first_kill", "first_untraded", "opening_survives"):
            ok = y > 0
            if task == "first_untraded":
                ok &= ~traded
            priority = np.where(ok, lag, 321)
            minimum = np.minimum.reduceat(priority, start)
            winner = ok & (lag == minimum[r])
            num = np.add.reduceat(winner.astype(int), start)
            use = num == 1
            if task == "opening_survives":
                use &= ~np.logical_or.reduceat(traded & winner, start)
            t = np.logical_or.reduceat((y == 1) & winner, start)
            for scope, m in dict(
                all=use, both_multiple=use & (count >= 2).all(1), equal=use & (count[:, 0] == count[:, 1])
            ).items():
                g = series[m]
                denom = boot @ np.bincount(g, minlength=n)
                truth = t[m]
                ref = forecasts["matched"][m]
                loss = (ref - truth) ** 2
                for name, v in forecasts.items():
                    pred = v[m]
                    diff = (pred - truth) ** 2 - loss
                    sims = boot @ np.bincount(g, weights=diff, minlength=n) / denom
                    lo, hi = np.quantile(sims, [0.025, 0.975])
                    acc = np.where(pred == 0.5, 0.5, (pred > 0.5) == truth)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            model=name,
                            all_windows=len(d),
                            no_qualifying=(num == 0).sum(),
                            tied=(num > 1).sum(),
                            eligible=use.sum(),
                            evaluated=m.sum(),
                            rounds=np.unique(rd[m]).size,
                            series=np.unique(g).size,
                            t_first=truth.sum(),
                            rate=truth.mean(),
                            predicted=pred.mean(),
                            lead_s=np.median(minimum[m]) / 64,
                            accuracy=acc.mean(),
                            brier=np.mean((pred - truth) ** 2),
                            matched_gain=diff.mean(),
                            low=lo,
                            high=hi,
                            positive=(np.bincount(g, weights=diff) > 0).sum(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapallocside.csv", index=False)
    print(
        out.query("scope=='all' and (task=='first_untraded' or model=='independent')").round(6).to_string(index=False)
    )


if __name__ == "__main__":
    main()
