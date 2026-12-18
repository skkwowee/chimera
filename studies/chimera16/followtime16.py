"""Describe timing bias in replyrisk16 on development cuts without fitting.

The full risk set allows a variable follow-up to the five-second cutoff.
A first loss by +192 ticks permits two seconds of follow-up within that
horizon. Round endings are terminal events. Also show the selected subset
whose round lasts the full two seconds, which can itself depend on outcomes.
Sight is a cut-time proxy toward a future credited player. These aggregates
must never enter the forecast features.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts
from replyrisk16 import I, J, targets


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    live = h[:, -1, :, 5] > 0
    r, e, kind = targets(live[:, I] & live[:, J])
    ok = r < n
    r, e, kind = r[ok], e[ok], kind[ok]
    a, b = I[e], J[e]
    assert len(r) == len(np.unique(r)) == 3353
    when = np.load(OUT / "outcomes-local.npz")["when"][r]
    first = when[np.arange(len(r)), b]
    end = round_limits(dev)[r]
    assert ((first > 0) & (first <= end)).all()
    second = np.sort(np.where(when > 0, when, 999), axis=1)[:, 1]
    lag = second - first
    assert (lag > 0).all()
    np.testing.assert_array_equal(kind > 0, second != 999)
    np.testing.assert_array_equal((kind >= 1) & (kind <= 3), lag <= 32)
    direct = when[np.arange(len(r)), a] == second
    np.testing.assert_array_equal(np.isin(kind, [1, 4]), direct)
    ids = np.arange(10)
    ally = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    visible = (ally & np.load(OUT / "pastview-local.npz")["possible"][r, -1, :, a]).any(1)
    has = ally.any(1)
    sets = dict(
        full_risk=first > 0,
        two_seconds=first <= 192,
        two_seconds_round_live=(first <= 192) & (end >= first + 128),
        last_two_seconds=first > 192,
        first_second=first <= 64,
        second_to_third=(first > 64) & (first <= 192),
    )
    rows = []
    for name, keep in sets.items():
        for group, mask in (
            ("all", first > 0),
            ("visible", visible),
            ("hidden_with_ally", has & ~visible),
            ("no_ally", ~has),
        ):
            use = keep & mask
            f = first[use]
            if not len(f):
                continue
            s = lag[use]
            k = direct[use]
            rows.append(
                dict(
                    sample=name,
                    group=group,
                    windows=len(f),
                    series=dev.series.iloc[r[use]].nunique(),
                    first_mean_s=f.mean() / 64,
                    first_median_s=np.median(f) / 64,
                    **{f"first_s{i + 1}": ((f > i * 64) & (f <= (i + 1) * 64)).sum() for i in range(5)},
                    horizon_short=(f > 192).sum(),
                    round_short=(end[use] < f + 128).sum(),
                    follow_mean_s=(np.minimum(end[use], 320) - f).mean() / 64,
                    any_second=(s <= 320).sum(),
                    any_rate=(s <= 320).mean(),
                    credited=k.sum(),
                    credited_rate=k.mean(),
                    second_2s=(s <= 128).sum(),
                    second_2s_rate=(s <= 128).mean(),
                    credited_2s=((s <= 128) & k).sum(),
                    credited_2s_rate=((s <= 128) & k).mean(),
                    credited_half_s=((s <= 32) & k).sum(),
                )
            )
    out = pd.DataFrame(rows)
    assert (out[[f"first_s{i}" for i in range(1, 6)]].sum(axis=1) == out.windows).all()
    for _, g in out.groupby("sample"):
        assert g.windows.iloc[0] == g.windows.iloc[1:].sum()
    print(out[out.group.isin(["visible", "hidden_with_ally"])].round(4).to_string(index=False))
    out.to_csv(Path(__file__).with_name("development") / "followtime.csv", index=False)


if __name__ == "__main__":
    main()
