"""Mutual contact windows and which side suffers the next loss.

One T/CT pair per window. When broadening to multiple pairs use the
smallest sum of current angular errors. The endpoint is first death of
any player in the next five seconds. Simultaneous deaths stay separate.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    view &= live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1].sum(-1)
    mutual = view[:, :5, 5:] & view[:, 5:, :5].transpose(0, 2, 1)
    count = mutual.sum((1, 2))
    now = degrees(h[:n, -1])
    old = degrees(h[:n, -2])
    error = now[:, :5, 5:] + now[:, 5:, :5].transpose(0, 2, 1)
    r = np.flatnonzero(count > 0)
    a, b = np.unravel_index(np.where(mutual[r], error[r], np.inf).reshape(len(r), 25).argmin(1), (5, 5))
    b = b + 5
    assert (view[r, a, b] & view[r, b, a]).all()
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:n, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    armed = ready[r, a] & ready[r, b]
    ticks = np.load(OUT / "outcomes-local.npz")["when"][r]
    t = np.where(ticks > 0, ticks, 999)
    first = t.min(1)
    resolved = (first < 999) & ((t == first[:, None]).sum(1) == 1)
    victim = t.argmin(1)

    # Positive difference always favors T. Cover from a teammate is a
    # second estimated sightline onto the opposing participant.
    def edge(z):
        return z[r, a].astype(float) - z[r, b]

    def aim(theta):
        return theta[r, b, a] - theta[r, a, b]

    cover = (view & ready[:, :, None]).sum(1)
    cover_edge = cover[r, b] - ready[r, a].astype(int) - cover[r, a] + ready[r, b].astype(int)
    own = aim(now)
    prev = aim(old)
    partial = rays[r, a, b].astype(int) - rays[r, b, a]
    hp = edge(h[:n, -1, :, 5])
    similar = abs(hp) < 20
    rows = []
    for sample, mask in [("single", count[r] == 1), ("all", count[r] > 0), ("multiple", count[r] > 1)]:
        for key, advantage, margin, use in [
            ("all", np.zeros(len(r)), 1, mask),
            ("ready", edge(ready), 1, mask),
            ("earlier", prev, 5, mask),
            ("current", own, 5, mask),
            ("earlier_ready", prev, 5, mask & armed),
            ("current_ready", own, 5, mask & armed),
            ("earlier_current_close", prev, 5, mask & (abs(own) < 5)),
            ("same_leader", prev, 5, mask & (np.sign(own) == np.sign(prev)) & (abs(own) >= 5) & (abs(prev) >= 5)),
            ("ready_cover", cover_edge, 1, mask),
            ("ready_cover_similar_hp", cover_edge, 1, mask & similar),
            ("current_similar_hp", own, 5, mask & similar & armed),
            ("earlier_similar_hp", prev, 5, mask & similar & armed),
            ("hp_similar_aim", hp, 20, mask & (abs(own) < 5) & armed),
            ("hp_better_aim", hp, 20, mask & (abs(own) >= 5) & (np.sign(hp) == np.sign(own)) & armed),
            ("hp_worse_aim", hp, 20, mask & (abs(own) >= 5) & (np.sign(hp) != np.sign(own)) & armed),
            ("partial_cover", partial, 1, mask),
            ("hp", edge(h[:n, -1, :, 5]), 20, mask),
        ]:
            direction = np.where(advantage >= margin, 1, np.where(advantage <= -margin, -1, 0))
            for label, m in [
                ("T", direction == 1),
                ("CT", direction == -1),
                ("tie", direction == 0),
                ("either", direction != 0),
            ]:
                ok = use & m
                if not ok.any():
                    continue
                q = ok & resolved
                favored = direction > 0
                success = q & ((victim >= 5) == favored)
                by = pd.Series(success[q]).groupby(dev.series.to_numpy()[r[q]]).mean()
                rows.append(
                    dict(
                        sample=sample,
                        feature=key,
                        advantage=label,
                        windows=ok.sum(),
                        series=dev.series.iloc[r[ok]].nunique(),
                        t_first=(q & (victim < 5)).sum(),
                        ct_first=(q & (victim >= 5)).sum(),
                        none=(ok & (first == 999)).sum(),
                        tied=(ok & ~resolved & (first < 999)).sum(),
                        t_member=(q & (victim == a)).sum(),
                        ct_member=(q & (victim == b)).sum(),
                        avoid_loss=success.sum() if label != "tie" else np.nan,
                        positive_series=(by > 0.5).sum() if label != "tie" else np.nan,
                        resolved_series=len(by),
                        t_wins=dev.win.to_numpy()[r[ok]].sum(),
                    )
                )
    out = pd.DataFrame(rows)
    assert (out.windows == out.t_first + out.ct_first + out.none + out.tied).all()
    out.to_csv(OUT / "threatbins.csv", index=False)
    print(
        out[(out["sample"] == "single") & ((out.advantage == "either") | (out.feature == "all"))].to_string(index=False)
    )


if __name__ == "__main__":
    main()
