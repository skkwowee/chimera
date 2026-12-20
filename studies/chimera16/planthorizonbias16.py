"""Descriptive development label support for competing preplant events.
No-plant rounds end by 115s in these data. Exact 115s is timing evidence
only, not a verified cause. Horizon endpoints are inclusive. End subgroups
partition no-plant ends. Conditional outcome summaries cannot be features.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    ix = np.flatnonzero(np.load(OUT / "forkpath-local.npz")["source"] > 0)
    dev = d.iloc[ix].reset_index(drop=True)
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    stop = round_limits(dev)
    plant = np.load(OUT / "plantregion-local.npz")["delay"][ix] * 64
    clock = dev.seconds.to_numpy()
    end = clock * 64 + stop
    win = dev.win.to_numpy()
    assert (plant > 0).all() and (stop > 0).all()
    assert (plant[np.isfinite(plant)] <= stop[np.isfinite(plant)]).all()
    assert (end[~np.isfinite(plant)] <= 115 * 64).all()
    rows = []
    for h in [5, 10, 20, 40]:
        planted = plant <= 64 * h
        ended = (stop <= 64 * h) & ~planted
        ongoing = ~(planted | ended)
        assert not np.isfinite(plant[ended]).any()
        if h == 20:
            assert ended[ix < n].sum() == 747 and planted[ix < n].sum() == 919
        for split, g in [("scored", ix < n), ("extra", ix >= n)]:
            for scope, m in dict(all=g, before_limit=clock + h < 115, reaches_limit=clock + h >= 115).items():
                a = g & m
                assert not (ongoing[a] & (clock[a] + h >= 115)).any()
                w = np.zeros(len(ix))
                w[a] = weights(dev.loc[a])
                for name, q in dict(
                    ongoing=ongoing,
                    plant=planted,
                    end=ended,
                    end_before110=ended & (end < 110 * 64),
                    end_110_to_under115=ended & (end >= 110 * 64) & (end < 115 * 64),
                    end_exact115=ended & (end == 115 * 64),
                ).items():
                    b = a & q
                    mass = w[b].sum()
                    rows.append(
                        dict(
                            split=split,
                            horizon=h,
                            scope=scope,
                            label=name,
                            eligible=a.sum(),
                            windows=b.sum(),
                            rounds=len(np.unique(rd[b])),
                            series=dev.series[b].nunique(),
                            rate=b.sum() / a.sum(),
                            t_wins=win[b].sum(),
                            t_rate=win[b].mean() if b.any() else np.nan,
                            weighted_rate=mass,
                            weighted_t_rate=w[b] @ win[b] / mass if mass else np.nan,
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "planthorizonbias.csv", index=False)
    print(table.query("split=='scored' and scope=='all'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
