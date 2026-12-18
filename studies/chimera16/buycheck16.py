"""Development phase offsets relative to clock, with round and series sensitivity.

Round 1 and 13 proxy regulation pistols. Later gear is equipment held by
survivors, not verified purchases. Groups overlap. Positive gain favors combined.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights
from scipy.special import expit, logit


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0].reset_index(drop=True)
    n = len(dev)
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(y, d.win.to_numpy()[:n])
    w = weights(dev)
    sid = dev.groupby("series").ngroup().to_numpy()
    rid = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = dev.groupby(["series", "demo", "round"]).seconds.transform("idxmin").to_numpy()
    assert (dev.seconds.to_numpy()[first] <= dev.seconds.to_numpy()).all()
    r = dev["round"].to_numpy()
    pistol = np.isin(r, [1, 13])
    state = h[:n, -1]
    pre = state[:, 0, 13] == 0
    live = state[:, :, 5] > 0
    count = live.reshape(n, 2, 5).sum(2)
    assert (count > 0).all()
    gear = (state[:, :, 7] * live).reshape(n, 2, 5).sum(2) / count
    equal = count[:, 0] == count[:, 1]
    rich = equal & (gear.min(1) >= 4000)
    poor = equal & (gear.min(1) < 1500)
    more = count[:, 0] > count[:, 1]
    opening = gear[first]
    groups = dict(
        all=np.ones(n, bool),
        pre=pre,
        pistol=pistol,
        nonpistol=~pistol,
        half1=(r <= 12),
        half2=(r >= 13) & (r <= 24),
        overtime=r > 24,
        half1_rich=rich & (r <= 12),
        half2_rich=rich & (r >= 13) & (r <= 24),
        half1_poor=poor & (r <= 12),
        half2_poor=poor & (r >= 13) & (r <= 24),
        rich=rich,
        poor=poor,
        poor_pistol=poor & pistol,
        poor_nonpistol=poor & ~pistol,
        poor_t=poor & (gear[:, 1] >= 1500),
        poor_ct=poor & (gear[:, 0] >= 1500),
        poor_both=poor & (gear.max(1) < 1500),
        t_more=more,
        even_t_adv=equal & (gear[:, 0] - gear[:, 1] >= 1000),
        even_ct_adv=equal & (gear[:, 1] - gear[:, 0] >= 1000),
        even_balance=equal & (abs(gear[:, 0] - gear[:, 1]) < 1000),
        start_high=opening.min(1) >= 4000,
        start_low=opening.min(1) < 1500,
        start_mid=(opening.min(1) >= 1500) & (opening.min(1) < 4000),
    )
    groups.update({f"map_{m}": dev["map"].eq(m).to_numpy() for m in sorted(dev["map"].unique())})
    rows = []
    for split in ("teams", "maps"):
        f = np.load(OUT / f"phasepatch-{split}-local.npz")
        p, q = f["clock"], f["combined"]
        change = pre & (rich | poor | more)
        np.testing.assert_allclose(
            q, np.where(change, expit(logit(p.clip(1e-7, 1 - 1e-7)) + 0.1 * (rich.astype(float) - poor + more)), p)
        )
        gain = (p - y) ** 2 - (q - y) ** 2
        for name, mask in groups.items():
            if name not in ("all", "pre") and not name.startswith("map_"):
                mask = mask & pre
            if not mask.any():
                continue
            v = w[mask] / w[mask].sum()
            by = np.bincount(sid[mask], weights=v * gain[mask])
            mass = np.bincount(sid[mask], weights=v)
            use = mass > 0
            omit = (by.sum() - by[use]) / (1 - mass[use]) if use.sum() > 1 else [np.nan]
            rows.append(
                dict(
                    split=split,
                    group=name,
                    windows=mask.sum(),
                    changed=(mask & change).sum(),
                    rounds=len(np.unique(rid[mask])),
                    series=use.sum(),
                    positive=(by > 0).sum(),
                    observed=v @ y[mask],
                    clock=v @ p[mask],
                    combined=v @ q[mask],
                    gain=by.sum(),
                    weighted_gain=w[mask] @ gain[mask],
                    omit_min=min(omit),
                    omit_max=max(omit),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "buycheck.csv", index=False)


if __name__ == "__main__":
    main()
