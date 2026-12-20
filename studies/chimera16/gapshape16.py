"""First quiet concentration vs incumbent residual after team geometry controls.

Development-only partial slopes per residual predictor SD. Fit nuisance
controls descriptively within sample, bootstrap series holding controls
fixed. Distances are Euclidean 3D, excluding dead slots. No causal claim.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapcarry16 import signals
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for split in ("teams", "maps"):
        r, bank = signals(h, split)
        cut = choose(rd[r], d.seconds.to_numpy()[r], r >= 0)
        idx = r[cut]
        assert len(idx) == 772
        frame = d.iloc[idx]
        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][idx].astype(float)
        y = frame.win.to_numpy() - p
        x = h[idx, -1].astype(float)
        live = x[:, :, 5] > 0
        side = np.arange(10) // 5
        dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        valid = live[:, :, None] & live[:, None, :]
        ally = valid & (side[:, None] == side) & ~np.eye(10, dtype=bool)
        enemy = valid & (side[:, None] != side)
        count = live.reshape(-1, 2, 5).sum(2)

        def team(v, live=live, count=count):
            return np.where(live, v, 0).reshape(-1, 2, 5).sum(2) / count

        def summary(v, live=live, team=team):
            mean = team(v)
            spread = np.sqrt((team(v**2) - mean**2).clip(min=0))
            floor = np.where(live, v, np.inf).reshape(-1, 2, 5).min(2)
            return np.c_[mean, spread, floor]

        spacing = summary(np.where(ally, dist, np.inf).min(2))
        diameter = np.where(ally, dist, 0).max(2).reshape(-1, 2, 5).max(2)
        spread = np.c_[spacing, diameter, team((dist * ally).sum(2) / (ally.sum(2).clip(min=1)))]
        nearest = summary(np.where(enemy, dist, np.inf).min(2))
        equipment = summary(x[:, :, 7])
        state = np.c_[
            np.ones(len(y)),
            count,
            team(x[:, :, 5]),
            p,
            p * p,
            frame.seconds.to_numpy(),
            pd.get_dummies(frame["map"]).to_numpy(),
        ]
        allcontrols = np.c_[state, equipment, spread, nearest]
        policies = dict(
            raw=state[:, :1],
            state=state,
            equipment=np.c_[state, equipment],
            spread=np.c_[state, equipment, spread],
            enemy=np.c_[state, equipment, nearest],
            all=allcontrols,
            proxies=np.c_[allcontrols, bank["distance"][cut], bank["aim"][cut]],
        )
        series = pd.factorize(frame.series)[0]
        n = series.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        for scope, m in dict(all=p >= 0, full=(count == 5).all(1)).items():
            g = series[m]
            for name in ["learned", "distance", "aim", "shuffle"]:
                values = np.c_[bank[name][cut][m], y[m]]
                for key, c in policies.items():
                    if key == "proxies" and name in ("distance", "aim"):
                        continue
                    a = c[m].astype(float)
                    a /= np.linalg.norm(a, axis=0).clip(min=1)
                    u, v = (values - a @ np.linalg.lstsq(a, values, rcond=None)[0]).T
                    ratio = u.std() / values[:, 0].std()
                    u /= u.std()
                    num = np.bincount(g, weights=u * v, minlength=n)
                    den = np.bincount(g, weights=u * u, minlength=n)
                    draw = w @ num / (w @ den)
                    low, high = np.quantile(draw, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=name,
                            controls=key,
                            rounds=m.sum(),
                            signal_r2=1 - ratio**2,
                            slope=num.sum() / den.sum(),
                            low=low,
                            high=high,
                            positive=(num > 0).sum(),
                            omit_low=((num.sum() - num) / (den.sum() - den)).min(),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapshape.csv", index=False)
    print(out.query("model=='learned' and (scope=='all' or controls=='all')").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
