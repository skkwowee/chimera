"""Count observed 5s damage sequences within development windows, for label auditing only.

The hitter and victim must be live at the cut. A reply means strictly later
damage to that hitter by a different victim-side player live at the cut, up
to forecast tick +320 inclusive. This includes credited utility damage. The
first pair is required to be unique for replies because only the earliest
damage tick per ordered pair is cached. A same-tick tie could hide a later
repeat hit. No-hit and tied windows are included in the timing counts.

Instant and delayed refer to the first death of anyone relative to first
damage. The victim's own death is counted separately. These are descriptive
counts. Later hits have less time for replies and rounds may end earlier.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def audit(live, damage, when):
    ids = np.arange(10)
    rival = ids[:, None] // 5 != ids[None, :] // 5
    valid = live[:, :, None] & live[:, None, :] & rival
    assert not ((when > 0) & ~live).any()
    assert damage.min() >= 0 and damage.max() <= 320
    assert when.min() >= 0 and when.max() <= 320
    t = np.where(valid & (damage > 0), damage, 999)
    first = t.min((1, 2))
    hit = first <= 320
    pairs = (t == first[:, None, None]) & hit[:, None, None]
    unique = pairs.sum((1, 2)) == 1
    death = np.where(when > 0, when, 999).min(1)
    died = death <= 320
    same = hit & (death == first)
    later = hit & died & (death > first)
    earlier = hit & (death < first)
    death_tie = died & ((when == death[:, None]).sum(1) > 1)
    # Select endpoints only for unique first events.
    r, a, b = np.where(pairs & unique[:, None, None])
    np.testing.assert_array_equal(r, np.flatnonzero(unique))
    ally = live[r] & (ids // 5 == b[:, None] // 5) & (ids != b[:, None])
    reply_tick = np.where(ally & (damage[r, :, a] > 0), damage[r, :, a], 999).min(1)
    assert (reply_tick > first[r]).all()
    reply = reply_tick <= 320
    alive_reply = (ally & (damage[r, :, a] > first[r, None]) & ((when[r] == 0) | (when[r] >= damage[r, :, a]))).any(1)
    assert not (alive_reply & ~reply).any()
    vdeath = when[r, b]
    assert not ((vdeath > 0) & (vdeath < first[r])).any()
    rows = []
    for band in range(6):
        period = np.ones(len(first), bool) if band == 0 else (first > (band - 1) * 64) & (first <= band * 64)
        for outcome, group in (
            ("all", np.ones(len(first), bool)),
            ("instant", same),
            ("delayed", later),
            ("no_death", ~died),
            ("prior_death", earlier),
            ("death_without_hit", died & ~hit),
        ):
            keep = period & group
            if not keep.any():
                continue
            selected = keep[r]
            instant = selected & (vdeath == first[r])
            delayed = selected & (vdeath > first[r])
            rows.append(
                dict(
                    hit_second=str(band) if band else "all",
                    first_death=outcome,
                    windows=keep.sum(),
                    no_hit=(keep & ~hit).sum(),
                    deaths=(keep & died).sum(),
                    first_death_ties=(keep & death_tie).sum(),
                    tied_hits=(keep & hit & ~unique).sum(),
                    unique_hits=selected.sum(),
                    with_ally=(selected & ally.any(1)).sum(),
                    ally_reply=(selected & reply).sum(),
                    ally_reply_live_at_hit=(selected & alive_reply).sum(),
                    reply_within_1s=(selected & reply & (reply_tick <= first[r] + 64)).sum(),
                    victim_instant=instant.sum(),
                    victim_delayed=delayed.sum(),
                    reply_after_instant=(instant & reply).sum(),
                    reply_after_delayed=(delayed & reply & (reply_tick > vdeath)).sum(),
                    victim_reply=(selected & (damage[r, b, a] > first[r])).sum(),
                    victim_reply_live_at_hit=(
                        selected & (damage[r, b, a] > first[r]) & ((vdeath == 0) | (vdeath >= damage[r, b, a]))
                    ).sum(),
                )
            )
    return pd.DataFrame(rows)


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    keys = ["series", "demo", "round", "seconds"]
    np.testing.assert_array_equal(d.iloc[:n][keys], dev[keys])
    with np.load(OUT / "outcomes-local.npz") as cache:
        table = audit(h[:n, -1, :, 5] > 0, cache["damage"][:n], cache["when"][:n])
    assert (table.no_hit + table.tied_hits + table.unique_hits == table.windows).all()
    assert (table.ally_reply <= table.with_ally).all()
    summary = table[table.hit_second == "all"]
    totals = summary.iloc[0]
    assert summary.windows.iloc[1:].sum() == n
    assert totals.windows == n and totals.deaths == 3370 and totals.windows - totals.no_hit == 4511
    assert summary[summary.first_death == "instant"].windows.item() == 1042
    assert table[(table.hit_second == "1") & (table.first_death == "all")].unique_hits.item() == 1506
    print(summary.to_string(index=False))
    table.to_csv(Path(__file__).with_name("development") / "replyaudit.csv", index=False)


if __name__ == "__main__":
    main()
