"""Historical teammate firing cascades, including no reply and multiple replies.

A sole living shooter fired in (−1s,−0.5s], peers were silent in that bin.
At −0.5s rank living teammates for a shot in (−0.5s,0]. Shared sight means
both could see the same live opponent at −0.5s. No survival filter on replies.
No bullet targets, hearing, intentional coordination or causation inferred.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    x = h[:, -2]
    shots = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    view = np.load(OUT / "pastview-local.npz")["possible"][:, 7]
    side = np.arange(10) // 5
    view &= side[:, None] != side
    shooter = shots[:, 2].reshape(-1, 2, 5)
    r, s = np.where(shooter.sum(2) == 1)
    j = s * 5 + shooter[r, s].argmax(1)
    ok = x[r, j, 5] > 0
    r, s, j = r[ok], s[ok], j[ok]
    peer = (side == s[:, None]) & (np.arange(10) != j[:, None]) & (x[r, :, 5] > 0)
    answer = shots[r, 3]
    prior = shots[r, :2].any(1)
    assert not (peer & shots[r, 2]).any()
    dist = np.linalg.norm(x[r, :, :3] - x[r, j, None, :3], axis=2)
    common = (view[r] & view[r, j, None, :]).any(2)
    has = view[r].any(2)
    source = has[np.arange(len(r)), j]
    assert not (common & ~source[:, None]).any()
    idx = np.arange(len(r))
    rows = []
    for group, g in [("scored", r < n), ("extra", r >= n)]:
        for scope, eligible, keep in [
            ("all", peer, g),
            ("quiet", peer & ~prior, g),
            ("new_shooter", peer & ~prior, g & ~prior[idx, j]),
            ("no_personal", peer & ~prior & ~has, g),
            ("all_hidden", peer & ~prior & ~has, g & ~source & ~prior[idx, j]),
            ("visible", peer & ~prior & has, g & source),
            ("no_shared", peer & ~prior, g & ~(peer & common & ~prior).any(1)),
        ]:
            valid = keep & (eligible.sum(1) >= 2)
            count = (eligible & answer).sum(1)
            rank = np.where(eligible, dist, np.inf).argsort(1, kind="stable")
            near, second = rank[:, :2].T
            shared = np.where(eligible & common, dist, np.inf).argmin(1)
            other = np.where(eligible & ~common, dist, np.inf).argmin(1)
            both = valid & (eligible & common).any(1) & (eligible & ~common).any(1)
            choose = np.where((eligible & common).any(1), shared, near)
            close = abs(dist[idx, shared] - dist[idx, other]) <= 250
            conflict = both & ~common[idx, near]
            for label, q, a, b in [
                ("nearest_second", valid, near, second),
                ("sight_nearest", valid, choose, near),
                ("disagree", conflict, shared, near),
                ("shared_other", both, shared, other),
                ("similar_range", both & close, shared, other),
            ]:
                if not q.any():
                    continue
                left = answer[idx, a]
                right = answer[idx, b]
                by = (
                    pd.Series((left.astype(float) - right)[q])
                    .groupby(d.series.to_numpy()[r[q]])
                    .agg(["sum", "size"])
                    .to_numpy()
                )
                draw = np.random.default_rng(16).integers(0, len(by), (3000, len(by)))
                top, bot = by[draw].sum(1).T
                lo, hi = np.quantile(top / bot, [0.025, 0.975])
                rows.append(
                    dict(
                        group=group,
                        scope=scope,
                        comparison=label,
                        opportunities=q.sum(),
                        windows=np.unique(r[q]).size,
                        series=len(by),
                        none=(q & (count == 0)).sum(),
                        single=(q & (count == 1)).sum(),
                        multiple=(q & (count > 1)).sum(),
                        left=left[q].sum(),
                        right=right[q].sum(),
                        left_only=(q & left & ~right).sum(),
                        right_only=(q & right & ~left).sum(),
                        uniform=(count[q] / eligible[q].sum(1)).sum(),
                        left_range=dist[idx, a][q].mean(),
                        right_range=dist[idx, b][q].mean(),
                        delta=(left[q].astype(float) - right[q]).mean(),
                        lower=lo,
                        upper=hi,
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "partnerfire.csv", index=False)


if __name__ == "__main__":
    main()
