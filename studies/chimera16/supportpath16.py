"""Rank helpers before the next firearm hit against a previous attacker.

Select one known opponent damaging each surviving victim in the preceding
second, including utility. Separate firearm-only check uses the historical
untied hit at age 33..96 ticks. Both endpoints alive at the forecast.
Predict first helper to hit that opponent, irrespective of victim replies.
Futures are labels only. Preserve opportunities with no helper response.
"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    live = h[:, -1, :, 5] > 0
    paths = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -2:].any(1)
    index = np.load(OUT / "retaliate-local.npz")["event"]
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].any(1)
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    rows = []
    side = np.arange(10)
    for label, mask, attacker in [
        ("prior_hp", past.sum(1) == 1, past.argmax(1)),
        ("prior_gun", (index[..., 0] > 0) & (index[..., 5] == 0), index[..., 1]),
    ]:
        r, j = np.where(mask & live)
        i = attacker[r, j]
        assert (i // 5 != j // 5).all()
        candidates = live[r] & (side // 5 == j[:, None] // 5) & (side != j[:, None])
        valid = live[r, i] & (candidates.sum(1) >= 2)
        t = gun[r, :, i]
        when = np.where(candidates & (t > 0), t, 999)
        first = when.min(1)
        quiet = ~(candidates & fire[r]).any(1)
        hidden = ~(candidates & view[r, :, i]).any(1)
        a = np.arange(len(r))
        for anchor, target in [("victim", j), ("attacker", i)]:
            z = paths[r, -1, :, target]
            direct = np.where(candidates, z[:, :, 0], np.inf)
            route = np.where(candidates, z[:, :, 3], np.inf)
            b = direct.argmin(1)
            c = route.argmin(1)
            unique = ((direct == direct.min(1, keepdims=True)).sum(1) == 1) & (
                (route == route.min(1, keepdims=True)).sum(1) == 1
            )
            trusted = (~candidates | (z[:, :, 4] > 0)).all(1)
            disagree = b != c
            for split, g in [("scored", r < n), ("extra", r >= n)]:
                for scope, s in dict(
                    all=valid,
                    disagree=disagree,
                    trusted=disagree & trusted,
                    quiet=disagree & quiet,
                    hidden=disagree & hidden,
                ).items():
                    q = g & valid & s & unique
                    for seconds in [1, 2, 3]:
                        answered = q & (first <= 64 * seconds)
                        winners = (when == first[:, None]) & answered[:, None]
                        straight = winners[a, b]
                        nav = winners[a, c]
                        ties = winners.sum(1) > 1
                        rows.append(
                            dict(
                                prior=label,
                                split=split,
                                anchor=anchor,
                                scope=scope,
                                seconds=seconds,
                                opportunities=q.sum(),
                                windows=np.unique(r[q]).size,
                                series=d.iloc[r[q]].series.nunique(),
                                no_action=(q & ~answered).sum(),
                                replies=answered.sum(),
                                ties=ties.sum(),
                                random=(winners.sum(1) / candidates.sum(1).clip(min=1)).sum(),
                                euclidean=straight.sum(),
                                navigation=nav.sum(),
                                euclidean_only=(straight & ~nav).sum(),
                                navigation_only=(nav & ~straight).sum(),
                                lead_1s=(answered & (first >= 64)).sum(),
                                lead_euclidean=(straight & (first >= 64)).sum(),
                                lead_navigation=(nav & (first >= 64)).sum(),
                                median_seconds=np.median(first[answered]) / 64 if answered.any() else np.nan,
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "supportpath.csv", index=False)


if __name__ == "__main__":
    main()
