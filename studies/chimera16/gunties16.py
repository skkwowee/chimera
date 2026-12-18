"""Audit damage labels against the first credited opposing elimination in 5s.

Both endpoints must be alive at the forecast. Pooled rows classify the first
damage tick across both channels. Separate rows restart the search for each
channel, so the first elimination can precede that channel's first hit.
Non-gun means outside fireclock16.GUNS, including unknown weapons. Pair match
rates require a unique first pair in both tasks. A matching elimination need
not involve the same weapon as the initial damage. Future labels only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(d.iloc[:n][keys], dev[keys])
    live = h[:n, -1, :, 5] > 0
    with np.load(OUT / "outcomes-local.npz") as data:
        who, when, damage = (data[k][:n] for k in ("who", "when", "damage"))
    z = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n]
    times = np.where(z > 0, z, 999)
    np.testing.assert_array_equal(times.min(3), np.where(damage > 0, damage, 999))
    ids = np.arange(10)
    valid = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    credit = (when > 0) & (who >= 0) & (who // 5 != ids // 5) & live & np.take_along_axis(live, who.clip(min=0), axis=1)
    death = np.where(credit, when, 999)
    first = death.min(1)
    has = first <= 320
    unique = has & ((death == first[:, None]).sum(1) == 1)
    b = death.argmin(1)
    a = who[np.arange(n), b]
    rows = []
    for scope, v in (("pooled", times.min(3)), ("gun_only", times[..., 0]), ("non_gun_only", times[..., 1])):
        t = np.where(valid, v, 999).min((1, 2))
        pairs = valid & (v == t[:, None, None]) & (t[:, None, None] <= 320)
        count = pairs.sum((1, 2))
        sole = count == 1
        i, j = divmod(pairs.reshape(n, 100).argmax(1), 10)
        joint = sole & unique
        exact = joint & (a == i) & (b == j)
        hit_type = (times == t[:, None, None, None]) & pairs[..., None]
        groups = {"all": count > 0}
        if scope == "pooled":
            assert (count > 0).sum() == 4511 and sole.sum() == 4344
            gun, other = hit_type.any((1, 2)).T
            groups.update(gun=gun & ~other, non_gun=other & ~gun, mixed=gun & other)
        for kind, mask in groups.items():
            for sec in range(6):
                selected = mask if sec == 0 else mask & (t > (sec - 1) * 64) & (t <= sec * 64)
                if not selected.any():
                    continue
                both = selected & joint
                matches = selected & exact
                rows.append(
                    dict(
                        scope=scope,
                        channel=kind,
                        hit_second=str(sec) if sec else "all",
                        windows=selected.sum(),
                        tied_pairs=(selected & (count > 1)).sum(),
                        unique_pairs=(selected & sole).sum(),
                        no_credit=(selected & ~has).sum(),
                        tied_credit=(selected & has & ~unique).sum(),
                        both_unique=both.sum(),
                        prior_elimination=(both & (first < t)).sum(),
                        same_attacker=(both & (a == i)).sum(),
                        same_victim=(both & (b == j)).sum(),
                        same_pair=matches.sum(),
                        reversed_pair=(both & (a == j) & (b == i)).sum(),
                        instant_match=(matches & (first == t)).sum(),
                        delayed_match=(matches & (first > t)).sum(),
                        pair_rate=matches.sum() / both.sum() if both.any() else np.nan,
                    )
                )
    report = pd.DataFrame(rows)
    assert (report.tied_pairs + report.unique_pairs == report.windows).all()
    assert (report.instant_match + report.delayed_match == report.same_pair).all()
    for _, g in report.groupby(["scope", "channel"]):
        for key in ["windows", "both_unique", "same_pair", "tied_pairs"]:
            assert g[key].iloc[0] == g[key].iloc[1:].sum()
    print(report[report.hit_second == "all"].round(4).to_string(index=False))
    report.to_csv(Path(__file__).with_name("development") / "gunties.csv", index=False)


if __name__ == "__main__":
    main()
