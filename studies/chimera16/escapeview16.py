"""Describe victim survival by potential sight at forecast and time to first hit.

Only unique first live opposing pair hits within 3 seconds qualify. The
earliest pooled damage must be firearm damage with no competing non-gun
event. Death is by any source on the hit tick or up to 128 ticks later.
Survival means no recorded death before that deadline or round end, whichever
comes first. Report round endings separately. This conditions on future hit
identity and timing and cannot provide input features or causal estimates.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(d.iloc[:n][keys], dev[keys])
    live = h[:n, -1, :, 5] > 0
    ids = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    with np.load(OUT / "outcomes-local.npz") as data:
        damage = data["damage"][:n]
        death = data["when"][:n]
        killer = data["who"][:n]
    guns = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n]
    first = np.where(valid & (damage > 0), damage, 999).min((1, 2))
    match = valid & (damage == first[:, None, None])
    unique = (match.sum((1, 2)) == 1) & (first <= 192)
    r, a, b = np.where(match & unique[:, None, None])
    keep = (guns[r, a, b, 0] == first[r]) & (guns[r, a, b, 1] != first[r])
    r, a, b = r[keep], a[keep], b[keep]
    tick = first[r]
    stop = round_limits(dev)[r]
    assert (tick <= stop).all() and (tick + 128 <= 320).all()
    delay = np.where(death[r, b] > 0, death[r, b] - tick, 999)
    assert (delay >= 0).all()
    instant = delay == 0
    delayed = (delay > 0) & (delay <= 128)
    survived = delay > 128
    early_end = stop < tick + 128
    view = np.load(OUT / "pastview-local.npz")["possible"]
    seen = view[r, -1, a, b]
    reverse = view[r, -1, b, a]
    groups = dict(
        all=np.ones(len(r), bool),
        mutual=seen & reverse,
        victim_only=~seen & reverse,
        attacker_only=seen & ~reverse,
        neither=~seen & ~reverse,
    )
    reference = pd.read_csv(Path(__file__).with_name("development") / "gunties.csv")
    for sec in range(1, 4):
        row = reference[
            (reference.scope == "pooled") & (reference.channel == "gun") & (reference.hit_second == str(sec))
        ]
        assert ((tick > (sec - 1) * 64) & (tick <= sec * 64)).sum() == row.unique_pairs.item()
    rows = []
    for label, group in groups.items():
        for lo, hi in ((0, 192), (0, 32), (32, 64), (64, 128), (128, 192)):
            mask = group & (tick > lo) & (tick <= hi)
            if not mask.any():
                continue
            after = mask & ~instant
            rows.append(
                dict(
                    sight=label,
                    from_seconds=lo / 64,
                    to_seconds=hi / 64,
                    windows=mask.sum(),
                    series=dev.series.iloc[r[mask]].nunique(),
                    mean_hit_seconds=tick[mask].mean() / 64,
                    instant=(mask & instant).sum(),
                    delayed=(mask & delayed).sum(),
                    delayed_same_attacker=(mask & delayed & (killer[r, b] == a)).sum(),
                    survived=(mask & survived).sum(),
                    round_ended_short=(mask & early_end).sum(),
                    survived_short=(mask & early_end & survived).sum(),
                    instant_rate=instant[mask].mean(),
                    survival_rate=survived[mask].mean(),
                    survival_after_nonfatal=survived[after].mean() if after.any() else np.nan,
                )
            )
    t = pd.DataFrame(rows)
    assert (t.instant + t.delayed + t.survived == t.windows).all()
    for _, frame in t.groupby("sight"):
        assert frame.windows.iloc[0] == frame.windows.iloc[1:].sum()
    assert t.windows.iloc[0] == t[t.sight != "all"].windows.sum() / 2
    print(t[(t.to_seconds - t.from_seconds == 3) | (t.to_seconds == 0.5)].round(4).to_string(index=False))
    t.to_csv(Path(__file__).with_name("development") / "escapeview.csv", index=False)


if __name__ == "__main__":
    main()
