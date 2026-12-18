"""Development-only descriptive gun damage races with multiple potential targets.

One row of analysis per live E and cutoff with >=2 visible opponents,
including at least one lacking reverse potential sight. Compare E's first
firearm HP damage to any of those opponents against their first firearm
damage to E. Only hits strictly 1..128 ticks ahead are future labels.
Unseen opponents are excluded except in the explicit any-attacker check.
Item, active clip and reload describe cutoff only, not later availability.
Visibility is estimated, ammo groups mix weapon classes and events can share
a window. Neither player awareness nor the effect of ammo is identified.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    with np.load(OUT / "pastview-local.npz") as f:
        v = f["possible"][:, -1]
    side = np.arange(10) // 5
    targets = v & (side[:, None] != side) & live[:, :, None] & live[:, None, :]
    blind = targets & ~targets.transpose(0, 2, 1)
    r, e = np.where((targets.sum(2) >= 2) & blind.any(2))
    t = targets[r, e]
    b = blind[r, e]
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    item, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, e].T
    ready = (item >= 4) & (clip > 0) & (reload == 0)
    groups = {
        "all": r >= 0,
        "ready": ready,
        "unready_or_unknown": ~ready,
        "empty_or_reloading": (item >= 4) & ((clip == 0) | (reload == 1)),
        "ready_1_10": ready & (clip <= 10),
        "ready_1_5": ready & (clip <= 5),
        "ready_6_10": ready & (clip > 5) & (clip <= 10),
        "ready_11plus": ready & (clip > 10),
        "ready_nonsniper_1_10": ready & (item == 5) & (clip <= 10),
        "ready_nonsniper_11plus": ready & (item == 5) & (clip > 10),
        "exactly_two": t.sum(1) == 2,
        "all_blind": (t == b).all(1),
        "mixed": (t != b).any(1),
    }
    # Future labels only. No outcome participates in defining cases or groups.
    damage = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    assert len(damage) == len(d)

    def when(z):
        return np.where((z > 0) & (z <= 128), z, 129)

    out = np.where(t, when(damage[r, e, :]), 129)
    incoming = when(damage[r, :, e])
    x = out.min(1)
    y = np.where(t, incoming, 129).min(1)
    victims = (out < 129).sum(1)
    assert ((victims > 0) == (x < 129)).all()
    rows = []
    for split, base in [("scored", r < n), ("extra", r >= n), ("pooled", r >= 0)]:
        for group, mask in groups.items():
            m = mask & base
            if not m.any():
                continue

            def count(condition, m=m):
                return (m & condition).sum()

            first = count(x < y)
            received = count(y < x)
            tie = count((x == y) & (x < 129))
            neither = count((x == 129) & (y == 129))
            assert first + received + tie + neither == m.sum()
            rows.append(
                dict(
                    split=split,
                    group=group,
                    cases=m.sum(),
                    windows=np.unique(r[m]).size,
                    rounds=np.unique(rounds[m]).size,
                    none=count(victims == 0),
                    one=count(victims == 1),
                    two_plus=count(victims >= 2),
                    all_targets=count(victims == t.sum(1)),
                    hit_blind=count(((out < 129) & b).any(1)),
                    dealt_first=first,
                    received_first=received,
                    tie=tie,
                    neither=neither,
                    received_first_any_enemy=count(incoming.min(1) < x),
                    two_plus_before_receiving=count((out < y[:, None]).sum(1) >= 2),
                    dealt_first_rate=first / m.sum(),
                    received_first_rate=received / m.sum(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "multirace.csv", index=False, float_format="%.6f")
    print(df.iloc[:, :15].to_string(index=False))


if __name__ == "__main__":
    main()
