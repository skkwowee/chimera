"""Offline event-aligned comparison, both directions plausible.
Eligibility uses the read window, so this is descriptive only."""

import numpy as np
import pandas as pd
from crocoiteeuclasechoice16 import development, wrap
from crocoitekornerupineevents16 import FILE, OUT, RAW, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(RAW) as b:
        s = a["s"]
        x = b["x"]
        e = a["events"]
        row, src, kind, j, time, dist, ang, alt, other, fake, match, strict, view, end = e.T
        row = row.astype(int)
        q = a["q"][row]
        u = a["u"][row]
        valid = a["available"][q]
        series = d.iloc[z["r"][s]].groupby("series").ngroup().to_numpy()[q]
        anchor = time.astype(int) + 16
        turn = wrap(x[q, -1, u, 3] - x[q, anchor, u, 3])
        left = np.sin(ang + np.deg2rad(turn))
        right = np.sin(fake + np.deg2rad(turn))
        diff = abs(np.cos(ang + np.deg2rad(turn)) - np.cos(fake + np.deg2rad(turn)))
        gate = (
            valid
            & (strict > 0)
            & (view == 0)
            & (time >= 0)
            & (time <= 16)
            & (left * right < 0)
            & (abs(left) > 0.25)
            & (abs(right) > 0.25)
        )
        for key, c, radius in (("shot", 0, 1800), ("step", 1, 1100)):
            for scope, mask in dict(
                all=gate,
                close=gate & (dist <= radius) & (other <= radius),
                other=gate & (src != z["p"][s[q]]),
                angle=gate & (diff < 0.5),
            ).items():
                candidates = np.flatnonzero(mask & (kind == c))
                if not len(candidates):
                    continue
                ordered = candidates[np.lexsort((dist[candidates], time[candidates], row[candidates]))]
                ids = ordered[np.unique(row[ordered], return_index=True)[1]]
                _, inv = np.unique(series[ids], return_inverse=True)
                n = inv.max() + 1
                weights = np.random.default_rng(773).multinomial(n, np.ones(n) / n, size=4000)[:, inv]

                def yaw(t, ids=ids):
                    return x[q[ids], anchor[ids] + t, u[ids], 3]

                def signed(t, ids=ids, yaw=yaw):
                    return np.clip(wrap(yaw(t + 16) - yaw(t)) * np.sign(left[ids]), -90, 90)

                for name, v in (("before", signed(-16)), ("after", signed(0)), ("change", signed(0) - signed(-16))):
                    low, high = np.quantile(weights @ v / weights.sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            kind=key,
                            scope=scope,
                            period=name,
                            n=len(ids),
                            series=n,
                            source_distance=dist[ids].mean(),
                            other_distance=other[ids].mean(),
                            degrees=v.mean(),
                            plus=(v >= 10).mean(),
                            minus=(v <= -10).mean(),
                            low=low,
                            high=high,
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitekornerupinetrace.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
