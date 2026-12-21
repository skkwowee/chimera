"""Retrospective Brier decomposition at observed opening death, development.

Each contribution uses ALL valid openers as denominator. Compare five-way
probabilities with fixed labels, never feed future pair identity to a model.
Prior pair damage runs from two seconds before the snapshot anchor through
the first death tick, pooling both directions and all causes. Onset is the
first firearm damage after anchor for that pair, not proof of fight onset.
Fire is per actor over the preceding 64 ticks including opening tick, with
no claim of its target. Sight is a potential view at the observed death.
"""

import numpy as np
import pandas as pd
from gapreplytiming16 import timeline
from history16 import DEST, OUT, development, load_forecasts


def strata(t, ix, h):
    i, j = t["second_killer"][ix], t["second_victim"][ix]
    y = t["reply"][ix]
    reply = y > 0
    first = t["first_tick"][ix]
    gap = t["second_tick"][ix] - first
    onset = t["gun_tick"][ix] - first
    with np.load(OUT / "outcomes-local.npz") as f:
        damage = f["damage"][ix]
    with np.load(OUT / "gaplivecache-local.npz") as f:
        at = np.searchsorted(f["r"], ix)
        np.testing.assert_array_equal(f["r"][at], ix)
        fire = f["fire"][at].any(1)
    with np.load(OUT / "gapliveview-local.npz") as f:
        np.testing.assert_array_equal(f["r"][at], ix)
        sight = f["possible"][at, -1]
        wall = f["wall"][at, -1]
    k = np.arange(len(ix))
    prior = t["prior_pair"][ix].copy()
    for a, b in [(i, j), (j, i)]:
        z = damage[k, a, b]
        prior |= reply & (z > 0) & (z <= first)
    already = np.isin(t["phase"][ix], [1, 2])
    assert (already <= prior).all()
    fresh = reply & ~prior
    late = reply & (gap >= 32)
    fast = reply & ~late
    new = late & fresh
    seen = sight[k, i, j] | sight[k, j, i]
    clear = wall[k, i, j] | wall[k, j, i]
    quiet = ~(fire[k, i] | fire[k, j])
    disjoint = np.isin(y, [2, 4])
    # Prospective subsets do not use the identity of the next pair.
    live = h[ix, -1, :, 5] > 0
    live[k, t["victim"][ix]] = False
    side = np.arange(10) // 5
    pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side[None, :])
    old = np.load(DEST / "contact_local.npy", mmap_mode="r")[ix, -4:].any(1)
    no_damage = ~((old | ((damage > 0) & (damage <= first[:, None, None]))) & pair).any((1, 2))
    no_view = ~(sight & pair).any((1, 2))
    assert not (no_damage & prior).any()
    groups = dict(
        all=y >= 0,
        survivors_no_damage=no_damage,
        survivors_no_damage_or_view=no_damage & no_view,
        none=~reply,
        fast_prior=fast & prior,
        fast_fresh=fast & fresh,
        late_prior=late & prior,
        late_fresh=new,
        fast_with_gun=fast & already,
        except_fast_with_gun=~(fast & already),
        except_fast_prior=~(fast & prior),
        late=late,
        after_half=reply & (gap > 32),
        after_second=reply & (gap >= 64),
        late_fresh_visible=new & seen,
        late_fresh_clear_hidden=new & clear & ~seen,
        late_fresh_blocked=new & ~clear,
        after_half_fresh=fresh & (gap > 32),
        after_half_fresh_visible=fresh & (gap > 32) & seen,
        after_half_fresh_unseen=fresh & (gap > 32) & ~seen,
        after_second_fresh_visible=fresh & (gap >= 64) & seen,
        after_second_fresh_unseen=fresh & (gap >= 64) & ~seen,
        after_second_fresh_blocked=fresh & (gap >= 64) & ~clear,
        late_or_none=~fast,
        late_fresh_or_none=new | ~reply,
        late_fresh_1s=new & (gap >= 64),
        late_fresh_gun32=new & (onset >= 32),
        late_fresh_gun64=new & (onset >= 64),
        late_fresh_unseen=new & ~seen,
        late_fresh_quiet=new & quiet,
        late_fresh_quiet_unseen=new & quiet & ~seen,
        late_fresh_disjoint=new & disjoint,
        late_fresh_trade=new & (y == 3),
        late_fresh_double=new & (y == 1),
    )
    np.testing.assert_array_equal(
        sum(groups[k].astype(int) for k in ("none", "fast_prior", "fast_fresh", "late_prior", "late_fresh")),
        np.ones(len(ix)),
    )
    summary = {}
    for name, mask in groups.items():
        hit = mask & (t["gun_tick"][ix] > 0)
        event = mask & reply
        summary[name] = dict(
            n=mask.sum(),
            openers=len(ix),
            double=(mask & (y == 1)).sum(),
            ally=(mask & (y == 2)).sum(),
            trade=(mask & (y == 3)).sum(),
            other=(mask & (y == 4)).sum(),
            prior_gun=(mask & already).sum(),
            killer_recent_fire=(event & fire[k, i]).sum(),
            pair_silent=(event & quiet).sum(),
            pair_possible=(event & seen).sum(),
            no_gun=(event & ~hit).sum(),
            median_onset_tick=np.median(onset[hit]) if hit.any() else None,
            median_gap_tick=np.median(gap[event]) if event.any() else None,
        )
    return groups, summary


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    records = []
    for split in ("teams", "maps", "extra"):
        ix = np.flatnonzero((t["killer"] >= 0) & ((np.arange(len(d)) >= n) == (split == "extra")))
        groups, summary = strata(t, ix, h)
        with np.load(OUT / f"gaplive-{split}-local.npz") as live, np.load(OUT / f"gapfresh-{split}-local.npz") as fresh:
            np.testing.assert_array_equal(ix, live["r"])
            np.testing.assert_array_equal(ix, fresh["r"])
            np.testing.assert_allclose(live["history"], fresh["history"], atol=1e-6)
            pred = {k: live[k] for k in ["full", "clock", "history"]}
            pred.update({k: fresh[k] for k in ["current", "sight", "combined", "walls"]})
        losses = {k: ((p - np.eye(5)[t["reply"][ix]]) ** 2).sum(1) for k, p in pred.items()}
        g = pd.factorize(d.series.iloc[ix])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        den = w @ np.bincount(g, minlength=m)
        for key, ref in [
            ("clock", "full"),
            ("history", "full"),
            ("history", "clock"),
            ("current", "history"),
            ("walls", "history"),
            ("walls", "current"),
            ("walls", "sight"),
            ("sight", "history"),
            ("combined", "history"),
            ("sight", "current"),
            ("combined", "sight"),
            ("combined", "full"),
        ]:
            delta = losses[ref] - losses[key]
            for name, mask in groups.items():
                if not mask.any():
                    continue
                change = np.bincount(g[mask], delta[mask], minlength=m)
                low, high = np.quantile((w @ change) / den, [0.025, 0.975])
                records.append(
                    dict(
                        split=split,
                        model=key,
                        ref=ref,
                        scope=name,
                        **summary[name],
                        series=np.unique(g[mask]).size,
                        positive_series=(change > 0).sum(),
                        brier=losses[key][mask].mean(),
                        gain=delta[mask].mean(),
                        contribution=change.sum() / len(ix),
                        low=low,
                        high=high,
                    )
                )
    table = pd.DataFrame(records)
    table.to_csv(OUT / "gapfreshdelay.csv", index=False)
    print(
        table.query("split=='maps' and model in ['history','combined'] and ref in ['clock','history']")[
            ["model", "ref", "scope", "n", "contribution", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
