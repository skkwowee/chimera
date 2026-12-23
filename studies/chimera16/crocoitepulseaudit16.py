"""Audit inclusive +16 landmark on fresh preplant injuries in development.

refugegrid16.extract indexes the exact parser tick for each slot, fills
missing rows with zero and zeroes all poses beyond the round. Its exclusion
of recent hits applies to the victim, not the shooter or the whole round.
Repeated landmarks need round-grouped evaluation. Future overlap and
available follow-up are diagnostics only. Never condition training on them.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import at, events, m, sample
from crocoiterolealert16 import timing


def main():
    z = sample()
    r, t, i, j = (z[k] for k in ("r", "t", "i", "j"))
    q = np.arange(len(r))
    source, victim = timing(z)
    live = z["dmg"] < at(z, -1)[q, j, 5]
    use = live & (source > 16) & (victim > 16)
    count = events(z)
    rows = []

    def add(scope, key, test, keep=use):
        mask = test & keep
        rows.append(
            dict(
                scope=scope,
                metric=key,
                n=int(mask.sum()),
                eligible=int(keep.sum()),
                rounds=len(np.unique(r[mask])),
                eligible_rounds=len(np.unique(r[keep])),
            )
        )

    add("base", "nonfatal", live, np.ones(len(q), bool))
    add("nonfatal", "eligible", use, live)
    add("nonfatal", "duelist_died_exactly_at_16", (source == 16) | (victim == 16), live)
    add("clock", "plant_by_16", t + 16 >= z["plant"])
    add("clock", "round_ended_before_16", z["remaining"] < 16)
    add("clock", "round_ends_before_128", z["remaining"] < 128)
    for h in (0, 8, 16):
        active = at(z, h)[:, :, 5] > 0
        event = z["live"] & (count("dead", -1, h) == 0)
        add("pose", "false_alive_" + str(h), (active & ~event).any(1))
        add("pose", "false_dead_" + str(h), (event & ~active).any(1))
        add("pose", "duelist_absent_" + str(h), ~(active[q, i] & active[q, j]))
        if h == 16:
            assert np.array_equal(active[use], event[use])
            assert (active[q, i] & active[q, j])[use].all()
    add("boundary", "any_death_at_16", (count("dead", 15, 16) > 0).any(1))
    add("boundary", "any_shot_at_16", (count("shot", 15, 16) > 0).any(1))
    add("boundary", "any_damage_at_16", (count("take", 15, 16) > 0).any(1))
    add("boundary", "other_injury_at_zero", count("take", -1, 0).sum(1) > 1)
    add("boundary", "victim_multiple_at_zero", count("take", -1, 0)[q, j] > 1)
    add("boundary", "victim_prior_64", count("take", -65, -1)[q, j] > 0)
    pair = (100 * r.astype(np.int64) + 10 * i + j) * 10**7 + t
    assert (count("pair", -1, 0, pair)[use] == 1).all()
    add("continuation", "repeat_pair_damage", count("pair", 0, 16, pair) > 0)
    add("continuation", "shooter_fired_before_hit", count("shot", -33, -1)[q, i] > 0)
    add("continuation", "shooter_fired_after_hit", count("shot", 0, 16)[q, i] > 0)
    add("continuation", "shooter_multiple_shots_0_16", count("shot", -1, 16)[q, i] > 1)
    add("continuation", "victim_already_firing", count("shot", -33, -1)[q, j] > 0)
    add("continuation", "victim_starts_firing", (count("shot", -33, -1)[q, j] == 0) & (count("shot", 0, 16)[q, j] > 0))
    assert (t < 10**7 - 128).all() and (t >= 128).all()
    for name, ids in (("all", np.ones_like(use)), ("eligible", use)):
        for tag, unit in (
            ("round", r),
            ("shooter", 10 * r + i),
            ("victim", 10 * r + j),
            ("pair", 100 * r + 10 * i + j),
        ):
            key = unit.astype(np.int64) * 10**7 + t
            bank = np.sort(key[ids])

            def n(h, bank=bank, key=key):
                return np.searchsorted(bank, key + h, "right")

            add(name, tag + "_same_tick", n(0) - n(-1) > 1)
            for h in (16, 112):
                add(name, tag + "_prior_" + str(h), n(-1) > n(-1 - h))
                add(name, tag + "_future_" + str(h), n(h) > n(0))
    df = pd.DataFrame(rows)
    df.to_csv(m.OUT / "crocoitepulseaudit.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
