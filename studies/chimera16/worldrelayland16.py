"""Fixed-clock helper exposures and competing deaths. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from worldrelaytrade16 import OUT, data, degrees, rays, read
from worldrelaywait16 import updates


def run(evaluate=None):
    d, _, _, lead, who, response, m, _, i, j, *_ = data(actors=True)
    active, _ = updates(d, lead, m, i, j)
    r = np.flatnonzero(active)
    assert len(r) == 3158
    z = read()
    src = d.source_row.to_numpy()[r]
    end = z["remaining"][src] - 8 - lead[r]
    delay = response[r] - lead[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    death = np.full((len(r), 10), 999)
    for k, h in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [d.key.iloc[h], d.key.iloc[h] + 1])
        _, tick, _, v, _, kind, _ = log[lo:hi].T
        dt = tick - d.clock.iloc[h] - lead[h]
        sel = (kind == 1) & (dt >= 0) & (dt <= end[k]) & (v >= 0) & (v < 10)
        np.minimum.at(death[k], v[sel], dt[sel])
    t = np.arange(len(r))
    trader = who[r, None] == np.arange(10)
    assert trader.sum() == 721 and (death[trader] > delay[who[r] >= 0]).all()
    assert (death[t, j[r]] == 0).all()
    joint = trader & (death <= delay[:, None] + 64)
    assert joint.sum() == 63
    rows = []
    series = np.unique(d.series.to_numpy()[r], return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    for clock in [0, 32, 64]:
        offset = 8 + lead[r] + np.minimum(clock, end)
        idx = np.searchsorted(z["off"], offset, side="right") - 1
        h = z["off"][idx]
        assert (h <= offset).all()
        pose = z["x"][src, idx]
        alive = (death > clock) & (pose[:, :, 5] > 0)
        risk = (end > clock) & alive[t, i[r]]
        helpers = m[r] & alive & risk[:, None]
        assert (helpers[trader] == (delay[who[r] >= 0] > clock)).all()
        others = alive & (np.arange(10) // 5 == i[r, None] // 5) & (np.arange(10) != i[r, None])
        wall, smoke = rays(d.iloc[r].reset_index(drop=True), pose, (z["tick"][src] + h - z["start"][src]) / 64)
        clear = wall & ~smoke & (pose[:, :, 14, None] < 0.1)
        if evaluate is not None:
            evaluate(
                clock,
                d.iloc[r].reset_index(drop=True),
                lead[r],
                i[r],
                pose,
                helpers,
                others,
                clear,
                death,
                trader,
                log,
                series,
                sample,
            )
            continue
        access = (others[:, :, None] & clear).any(1)
        focus = degrees(pose)[t, :, i[r]] <= 16
        near = np.linalg.norm(pose[:, :, :3] - pose[t, i[r], None, :3], axis=-1) <= 600
        if clock == 0:
            frozen = access.copy()
        swap = access[t[:, None], rotate(helpers)]
        assert ((swap & helpers).sum(1) == (access & helpers).sum(1)).all()
        # A different outcome is dying within one second without making the return.
        miss = (death <= clock + 64) & ~trader
        for group, mask in [
            ("all", helpers),
            ("near_aim", helpers & near & focus),
            ("multi", helpers & (helpers.sum(1) > 1)[:, None]),
        ]:
            for rule, flag in [
                ("total", np.ones_like(access)),
                ("current", access),
                ("frozen", frozen),
                ("swap", swap),
            ]:
                sel = mask & flag
                if not sel.any():
                    continue
                hits = sel & joint

                def gap(target, sel=sel, mask=mask, swap=swap):
                    delta = ((sel.astype(int) - (mask & swap).astype(int)) * target).sum(1)
                    return np.quantile(np.bincount(series, weights=delta)[sample].sum(1), [0.025, 0.975])

                lo, hi = gap(joint)
                ml, mh = gap(miss)
                rows.append(
                    dict(
                        clock=clock,
                        group=group,
                        rule=rule,
                        episodes=sel.any(1).sum(),
                        helpers=sel.sum(),
                        returns=(sel & trader).sum(),
                        joint=hits.sum(),
                        failed_death=(sel & miss).sum(),
                        lead_ticks=np.median(delay[hits.any(1)] - clock) if hits.any() else np.nan,
                        swap_joint_lo=lo,
                        swap_joint_hi=hi,
                        swap_fail_lo=ml,
                        swap_fail_hi=mh,
                    )
                )
    if evaluate is not None:
        return
    out = pd.DataFrame(rows)
    print(out.query("group!='multi'").to_string(index=False))
    out.to_csv(OUT / "worldrelayland16_counts.csv", index=False)


if __name__ == "__main__":
    run()
