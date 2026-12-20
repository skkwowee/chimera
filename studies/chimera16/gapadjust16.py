"""Partial associations at the first eligible quiet snapshot of each round.
Residualize within the development sample only. Bootstrap series of residuals
holding fitted controls fixed. No out-of-sample gain is claimed.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from history16 import OUT, development, load_forecasts


def main():
    d = load_forecasts()[0]
    h = development()[1]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gappool-{split}-local.npz")
        k = np.load(OUT / f"gaptimely-{split}-local.npz")
        r, e, i, j = [k[a] for a in ("r", "e", "i", "j")]
        f = d.iloc[r]
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        cut = choose(rd, f.seconds.to_numpy(), r >= 0)
        assert len(cut) == 772
        frame = f.iloc[cut]
        x = h[r[cut], -1]
        live = x[:, :, 5] > 0
        counts = live.reshape(-1, 2, 5).sum(2)

        def team_sum(channel, live=live, x=x):
            return (live * x[:, :, channel]).reshape(-1, 2, 5).sum(2)

        p = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"][r[cut]]
        y = frame.win.to_numpy() - p
        score = z["total"]
        load = np.zeros((len(r), 10))
        for slot in (i, j):
            np.add.at(load, (e, slot), score)
        mass = load[cut].reshape(-1, 2, 5)
        share = mass / mass.sum(2, keepdims=True)
        signed = (share[:, 0] ** 2).sum(1) - (share[:, 1] ** 2).sum(1)
        group = pd.factorize(frame.series)[0]
        n = group.max() + 1
        boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        simple = np.c_[
            np.ones(len(y)), counts, 1 / counts, team_sum(5), team_sum(7), frame.seconds.to_numpy(), p, p * p
        ]
        full = np.c_[simple, pd.get_dummies(frame["map"]).to_numpy(), np.log(mass[:, 0].sum(1))]
        for scope, m in dict(all=p >= 0, equal=counts[:, 0] == counts[:, 1], full=(counts == 5).all(1)).items():
            for key, c in dict(raw=simple[:, :1], state=simple, adjusted=full).items():
                a = c[m].astype(float)
                a /= np.linalg.norm(a, axis=0).clip(min=1)
                values = np.c_[signed[m], y[m]]
                residual = values - a @ np.linalg.lstsq(a, values, rcond=None)[0]
                u, v = residual.T
                u /= u.std()
                g = group[m]
                num = np.bincount(g, u * v, minlength=n)
                den = np.bincount(g, u * u, minlength=n)
                samples = (boot @ num) / (boot @ den)
                omitted = []
                for held in range(n):
                    keep = g != held
                    b = a[keep]
                    left, right = (values[keep] - b @ np.linalg.lstsq(b, values[keep], rcond=None)[0]).T
                    omitted.append(np.mean(left * right) / left.std())
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        controls=key,
                        rounds=m.sum(),
                        slope=num.sum() / den.sum(),
                        low=np.quantile(samples, 0.025),
                        high=np.quantile(samples, 0.975),
                        positive=(num > 0).sum(),
                        omit_low=min(omitted),
                        omit_high=max(omitted),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gapadjust.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
