"""Retrospective decomposition of conditional next-death forecasts.

First firearm player_hurt per direction after the forecast through the
second death. A later first hit does not prove the engagement began later.
Labels do not record missed shots, perception, or a causal connection.
All ticks are 64 Hz relative to cutoff. Only the round through +320 is
observed, sufficient for the +192, then +128 strict event definition.
Positive Brier contribution uses all valid opening deaths as denominator.
"""

import numpy as np
import pandas as pd
from gapreplychain16 import labels
from history16 import DEST, OUT, development, load_forecasts


def timeline(h):
    """Phase 0 absent reply, 1 before, 2 simultaneous, 3 after, 4 no gun evidence."""
    killer, victim, reply = labels(h)
    with np.load(OUT / "outcomes-local.npz") as data:
        delay, who, damage = data["when"], data["who"], data["damage"]
    raw = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    assert raw.shape == (len(h), 10, 10, 2) and raw.min() >= 0 and raw.max() <= 320
    pooled = np.where(raw > 0, raw, 999).min(3)
    np.testing.assert_array_equal(np.where(pooled == 999, 0, pooled), damage)
    gun = np.where(raw[:, :, :, 0] > 0, raw[:, :, :, 0], 999)
    r = np.arange(len(h))
    valid = reply > 0
    when = np.where(delay > 0, delay, 999)
    j, k, l = when.argsort(1)[:, :3].T
    i = who[r, k]
    first = np.where(killer >= 0, when[r, j], 0)
    second = np.where(valid, when[r, k], 0)
    assert (
        (first[valid] > 0)
        & (first[valid] <= 192)
        & (second[valid] > first[valid])
        & (second[valid] <= first[valid] + 128)
        & (second[valid] < when[r[valid], l[valid]])
    ).all()
    # Include return fire from the second victim, but never after their death.
    out, back = gun[r, i, k], gun[r, k, i]
    earliest = np.minimum(out, back)
    phase = np.select([~valid, earliest > second, earliest < first, earliest == first], [0, 4, 1, 2], default=3)
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    distinct = valid & (i != killer) & (i // 5 != victim // 5)
    return dict(
        killer=killer,
        victim=victim,
        reply=reply,
        second_killer=np.where(valid, i, -1),
        second_victim=np.where(valid, k, -1),
        first_tick=first,
        second_tick=second,
        gun_tick=np.where(earliest <= second, earliest, 0),
        phase=phase,
        both_same_tick=(earliest <= second) & (out == back),
        victim_hit_first=(back <= second) & (back < out),
        non_gun_only=(earliest > second) & valid & (np.minimum(pooled[r, i, k], pooled[r, k, i]) <= second),
        prior_pair=valid & (prior[r, i, k] | prior[r, k, i]),
        hit_first_victim_before=distinct & (gun[r, i, victim] < first),
        hit_first_victim_tied=distinct & (gun[r, i, victim] == first),
        hit_opener_before=valid & (i // 5 != killer // 5) & (gun[r, i, killer] < first),
        tied_second=(first > 0) & (when[r, k] == when[r, l]) & (when[r, k] <= first + 128),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    rows = []
    for split in ["teams", "maps", "extra"]:
        test = (np.arange(len(d)) >= n) == (split == "extra")
        ix = np.flatnonzero(test & (t["killer"] >= 0))
        with np.load(OUT / f"gapreplychain-{split}-local.npz") as z:
            r, i, j = z["r"], z["i"], z["j"]
            a, b = t["killer"][ix], t["victim"][ix]
            at = np.searchsorted(r * 100 + i * 10 + j, ix * 100 + np.minimum(a, b) * 10 + np.maximum(a, b))
            np.testing.assert_array_equal(r[at], ix)
            np.testing.assert_array_equal(i[at], np.minimum(a, b))
            np.testing.assert_array_equal(j[at], np.maximum(a, b))
            y = t["reply"][ix]
            losses = {name: ((z[name][at, a // 5] - np.eye(5)[y]) ** 2).sum(1) for name in ("base", "full")}
        phase = t["phase"][ix]
        delta = losses["base"] - losses["full"]
        g = pd.factorize(d.series.iloc[ix])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        den = w @ np.bincount(g, minlength=m)
        for outcome, group in dict(
            all=y >= 0,
            strict=y > 0,
            disjoint=(y == 2) | (y == 4),
            none=y == 0,
            double=y == 1,
            ally=y == 2,
            trade=y == 3,
            other=y == 4,
        ).items():
            for timing, mask in dict(
                all=phase >= 0,
                no_reply=phase == 0,
                before=phase == 1,
                same=phase == 2,
                after=phase == 3,
                unknown=phase == 4,
                by_opening=(phase == 1) | (phase == 2),
                after_no_prior=(phase == 3) & ~t["prior_pair"][ix],
            ).items():
                use = group & mask
                if not use.any():
                    continue
                selected = ix[use]
                changes = np.bincount(g[use], delta[use], minlength=m)
                lo, hi = np.quantile((w @ changes) / den, [0.025, 0.975])
                first = t["first_tick"][selected]
                gun = t["gun_tick"][selected]
                second = t["second_tick"][selected]
                counts = {
                    key: t[key][selected].sum()
                    for key in (
                        "both_same_tick",
                        "victim_hit_first",
                        "non_gun_only",
                        "prior_pair",
                        "hit_first_victim_before",
                        "hit_first_victim_tied",
                        "hit_opener_before",
                        "tied_second",
                    )
                }
                rows.append(
                    dict(
                        split=split,
                        outcome=outcome,
                        timing=timing,
                        n=len(selected),
                        openers=len(ix),
                        series=np.unique(g[use]).size,
                        positive_series=(changes > 0).sum(),
                        median_open_tick=np.median(first),
                        median_hit_tick=np.median(gun[gun > 0]) if (gun > 0).any() else None,
                        median_hit_minus_open=np.median((gun - first)[gun > 0]) if (gun > 0).any() else None,
                        median_death_gap=np.median((second - first)[second > 0]) if (second > 0).any() else None,
                        **counts,
                        base=losses["base"][use].mean(),
                        full=losses["full"][use].mean(),
                        gain=delta[use].mean(),
                        contribution=changes.sum() / len(ix),
                        low=lo,
                        high=hi,
                    )
                )
        np.testing.assert_allclose(
            sum(
                rec["contribution"]
                for rec in rows
                if rec["split"] == split
                and rec["outcome"] == "all"
                and rec["timing"] in ["no_reply", "before", "same", "after", "unknown"]
            ),
            delta.mean(),
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapreplytiming.csv", index=False)
    print(
        table.query("outcome=='all'")[["split", "timing", "n", "contribution", "low", "high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
