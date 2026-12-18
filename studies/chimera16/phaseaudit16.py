"""Exploratory calibration of preplant territory forecasts with series omissions.

Residuals orient to T unless explicitly folded toward the richer or larger
side. First uses the earliest scored window in each round. Repeated preplant
windows retain benchmark weights before conditioning on each slice.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d, h, _, _ = development()
    f = load_forecasts()[0].reset_index(drop=True)
    n = len(f)
    y = f.win.to_numpy()
    np.testing.assert_array_equal(y, d.win.to_numpy()[:n])
    sid = f.groupby("series").ngroup().to_numpy()
    groups = f.groupby(["series", "demo", "round"])
    rid = groups.ngroup().to_numpy()
    sec = f.seconds.to_numpy()
    first = sec == groups.seconds.transform("min").to_numpy()
    x = h[:n, -1]
    live = x[:, :, 5] > 0
    pre = x[:, 0, 13] == 0
    assert first.sum() == len(np.unique(rid)) and pre[first].all()
    count = live.reshape(n, 2, 5).sum(2)
    diff = count[:, 0] - count[:, 1]
    gear = (x[:, :, 7] * live).reshape(n, 2, 5).sum(2)
    lead = gear[:, 0] - gear[:, 1]
    parity = diff == 0
    close = abs(lead) < 2500
    weak = gear.min(1) < 1500 * count.min(1)
    masks = dict(
        all=pre,
        full=live.all(1),
        even=parity,
        even_depleted=parity & ~live.all(1),
        t_plus=diff > 0,
        ct_plus=diff < 0,
        even_balanced=parity & close,
        even_poor=parity & weak,
        even_both_rich=parity & (gear.min(1) >= 4000 * count.min(1)),
        even_t_rich=parity & (lead >= 2500),
        even_ct_rich=parity & (lead <= -2500),
        even_richer=parity & ~close,
        even_big_buy=parity & (abs(lead) >= 7500),
        larger=~parity,
        larger_less_gear=diff * lead < 0,
    )
    for k, m in [("early", sec <= 30), ("middle", (sec > 30) & (sec <= 60)), ("late", sec > 60)]:
        masks[k] = m
        masks[k + "_balanced"] = m & parity & close
        masks[k + "_richer"] = m & parity & ~close
        masks[k + "_larger"] = m & ~parity
    rows = []
    for split in ("teams", "maps"):
        mix = np.load(OUT / f"territorymix-{split}-local.npz")
        p = mix["pressure_player"]
        for phase, index in [("first", first), ("pre", pre)]:
            w = weights(f).copy()
            if phase == "first":
                w[index] = weights(f[index])
            for label, flag in masks.items():
                ix = np.flatnonzero(index & flag)
                if len(np.unique(rid[ix])) < 40:
                    continue
                v = w[ix] / w[ix].sum()
                orient = lead if label.endswith(("_richer", "_big_buy")) else diff if "larger" in label else np.ones(n)

                def fold(a, ix=ix, orient=orient):
                    return np.where(orient[ix] > 0, a[ix], 1 - a[ix])

                gap = fold(y) - fold(p)
                num = np.bincount(sid[ix], weights=v * gap)
                mass = np.bincount(sid[ix], weights=v)
                use = mass > 0
                omit = (v @ gap - num[use]) / (1 - mass[use])
                rows.append(
                    dict(
                        split=split,
                        phase=phase,
                        slice=label,
                        windows=len(ix),
                        rounds=len(np.unique(rid[ix])),
                        series=use.sum(),
                        positive=(num > 0).sum(),
                        actual=v @ fold(y),
                        forecast=v @ fold(p),
                        gap=v @ gap,
                        omit_min=omit.min(),
                        omit_max=omit.max(),
                        pressure_gap=v @ (fold(y) - fold(mix["pressure"])),
                        brier=v @ (gap**2),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "phaseaudit.csv", index=False)
    out["signed"] = abs(2 * out.positive - out.series)
    print(out[out.series >= 14].sort_values("signed").tail(20).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
