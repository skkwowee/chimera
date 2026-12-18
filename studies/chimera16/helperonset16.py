"""Development victim-window counts for untied firearm hits sampled by hitreply16.

A helper is a teammate alive at the last snapshot strictly before impact.
Sight is potential shooter visibility at that snapshot (1..32 ticks before).
Prior and post are 1..32 ticks each side, with tick zero omitted. Prior
engagement and sight can belong to different helpers. Fire order compares
the earliest teammate discharge at any target to the victim's own discharge.
Lethal hits preclude victim replies. Repeated windows can share a round.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development


def main():
    d, h, _, _ = development()
    with np.load(OUT / "retaliate-local.npz") as z:
        e = z["event"]
        assert len(e) == len(d)
        r, j = np.where((e[..., 0] > 0) & (e[..., 5] == 0))
        ans = z["answer"][r, j]
    age, i, _, hp, _, _ = e[r, j].T
    assert ((age > 32) & (age <= 96) & (i // 5 != j // 5)).all()
    k = 15 - age // 32
    assert (h[r, k, j, 5] > 0).all() and (h[r, k, i, 5] > 0).all()
    other = (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    ally = other & (h[r, k, :, 5] > 0)
    with np.load(OUT / "pastview-local.npz") as z:
        possible = z["possible"][r, k - 8, :, i] & ally

    def any_event(c):
        return (ans[:, :, c] > 0) & ally

    def first(c):
        return np.where(any_event(c), ans[:, :, c], 33).min(1)

    shot = first(0)
    hit = first(1)
    own = ans[np.arange(len(j)), j, 0]
    own = np.where(own > 0, own, 33)
    assert (own[hp == 0] == 33).all()
    assert not ((ans[:, :, 1] > 0) & other & ~ally).any()
    active = any_event(3).any(1)
    engaged = any_event(4).any(1)
    sight = possible.any(1)
    order = np.select(
        [(shot < own) & (own < 33), (own < shot) & (shot < 33), (own == shot) & (shot < 33), shot < 33, own < 33],
        ["helper_first", "victim_first", "tie", "helper_only", "victim_only"],
        default="neither",
    )
    rows = []

    def record(axis, label, m):
        for status, condition in [("lethal", hp == 0), ("nonlethal", hp > 0)]:
            a = m & condition
            if not a.any():
                continue
            rows.append(
                dict(
                    axis=axis,
                    group=label,
                    status=status,
                    events=a.sum(),
                    any_helper_fire=(shot[a] < 33).sum(),
                    reply=(hit[a] < 33).sum(),
                    rate=(hit[a] < 33).mean(),
                    first_hit_7_32=((hit[a] > 6) & (hit[a] < 33)).sum(),
                    hit_by_sighted=(possible & any_event(1)).any(1)[a].sum(),
                    uniform_one_sight_hits=(any_event(1)[a].sum(1) / ally[a].sum(1)).sum()
                    if axis == "assignment"
                    else np.nan,
                    hit_by_prior_attacker=(any_event(4) & any_event(1)).any(1)[a].sum(),
                    hit_by_first_firer=(any_event(1) & (ans[:, :, 0] == shot[:, None])).any(1)[a].sum(),
                )
            )

    record("all", "all", r >= 0)
    record("eligible", "no_ally", ~ally.any(1))
    # When one teammate has sight, compare to assigning that sight uniformly to a live helper.
    unique = (possible.sum(1) == 1) & (ally.sum(1) >= 2)
    record("assignment", "one_sight", unique)
    record("assignment", "quiet_one_sight", unique & ~active & ~engaged)
    for name, mask in [("quiet", ~active & ~engaged), ("firing_no_hit", active & ~engaged), ("prior_hit", engaged)]:
        for s in [0, 1]:
            record("prior_sight", name + "_sight" + str(s), mask & (sight == s) & ally.any(1))
    for name in np.unique(order):
        record("fire_order", name, order == name)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "helperonset.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
