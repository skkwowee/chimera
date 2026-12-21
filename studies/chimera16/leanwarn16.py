"""One spectator C4 clock warning per development round.

Signal the earliest sampled instant at which the estimated route to the
nearer plant region plus a nominal plant allowance exceeds time left.
Unobserved C4 locations abstain. The 220-unit pace is the heuristic
used in leanclock16. Check alternative pace, direct route with no pickup
leg, low time alone and no current carrier. Test current inventory using
a different living T. Later plants, winners and end times only score
the call, never select it. A CT win with no plant at exactly 115s is
a clock-end proxy. Do not infer an engine reason or rule out a T win.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts


def first(mask, group, sec):
    ids = np.flatnonzero(mask)
    order = ids[np.argsort(sec[ids], kind="stable")]
    sel = order[np.unique(group[order], return_index=True)[1]]
    assert len(sel) == len(np.unique(group[ids]))
    return sel


def bounds(y, g):
    code = pd.factorize(g)[0]
    mass = np.bincount(code)
    hits = np.bincount(code, y)
    n = len(mass)
    counts = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)
    return np.quantile(counts @ hits / (counts @ mass), [0.025, 0.975])


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "leanclock-local.npz") as z:
        pre, known, held, travel, skip, left = [z[k] for k in ["pre", "known", "held", "travel", "skip", "left"]]
    np.testing.assert_array_equal(pre, ~h[:, -1, :, 13].any(1))
    with np.load(OUT / "pressgrid-local.npz") as z:
        live = z["live"]
        c = z["carrier"]
        old = z["dist"][:, :, -1, :, 0]
    alt = c[np.arange(len(d))[:, None], rotate(live)] & live
    np.testing.assert_array_equal(alt.sum(1), held)
    wrong = np.where(held[:, None], (old * alt[:, None]).sum(2), travel)
    sec = d.seconds.to_numpy()
    assert np.array_equal(left, 115 - sec)
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    length = travel.min(1)

    def call(dist, speed=220):
        return known & (left < 3.2 + dist / speed)

    rules = dict(
        route=call(length),
        fast=call(length, 250),
        slow=call(length, 180),
        skip=call(skip.min(1)),
        wrong=call(wrong.min(1)),
        last5=left <= 5,
        no_holder=~held & (left <= 15),
        early=call(length) & (left >= 10),
        held=call(length) & held,
        drop=call(length) & ~held,
    )
    # Freeze alerts before consulting any outcome.
    calls = {name: first(mask & pre, group, sec) for name, mask in rules.items()}
    duration = round_limits(d) / 64
    plant_delay = np.load(OUT / "plantregion-local.npz")["delay"]
    plant = np.isfinite(plant_delay)
    t = d.win.to_numpy().astype(bool)
    clock = pre & ~plant & ~t & (duration == left)
    assert (plant_delay[pre & plant] > 0).all()
    assert (plant_delay[pre & plant] <= left[pre & plant]).all()
    p = np.zeros(len(d))
    with np.load(OUT / "leanfield-local.npz") as z:
        np.testing.assert_array_equal(z["r"], np.flatnonzero(pre))
        p[pre] = z["choice"]
    base = np.zeros(len(d))
    base[pre] = np.load(OUT / "pressmatch-local.npz")["base"]
    rows = []
    for split, mask in dict(all=pre, core=pre & (np.arange(len(d)) < n), extra=pre & (np.arange(len(d)) >= n)).items():
        total = len(np.unique(group[mask]))
        timeouts = len(np.unique(group[mask & clock]))
        for rule, r in calls.items():
            use = r[mask[r]]
            obs = ~t[use]
            lo, hi = bounds(obs, d.series.to_numpy()[use])
            series = np.unique(d.series.to_numpy()[use]).size
            rows.append(
                dict(
                    split=split,
                    rule=rule,
                    rounds=total,
                    series=series,
                    n=len(use),
                    coverage=len(use) / total,
                    ct=obs.sum(),
                    t=(~obs).sum(),
                    ct_rate=obs.mean(),
                    low=lo,
                    high=hi,
                    ct_mean=1 - p[use].mean(),
                    base_mean=1 - base[use].mean(),
                    brier=((p[use] - t[use]) ** 2).mean(),
                    base_brier=((base[use] - t[use]) ** 2).mean(),
                    no_plant=(~plant[use]).sum(),
                    plant=plant[use].sum(),
                    t_plant=(t[use] & plant[use]).sum(),
                    clock_end=clock[use].sum(),
                    possible_clock=timeouts,
                    clock_recall=clock[use].sum() / timeouts,
                    median_left=np.median(left[use]),
                    median_lead=np.median(duration[use]),
                    lead5=(duration[use] >= 5).sum(),
                    lead10=(duration[use] >= 10).sum(),
                    held=held[use].sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "leanwarn.csv", index=False)
    print(out.query("split=='all'").round(4).to_string(index=False))
    r = calls["route"]
    np.savez(
        OUT / "leanwarn-local.npz",
        r=r,
        delay=plant_delay[r],
        end=duration[r],
        plant=plant[r],
        clock=clock[r],
        p=p[r],
        base=base[r],
    )
    for i in r[t[r] | plant[r]]:
        print(
            i, d.demo.iloc[i], d["round"].iloc[i], left[i], travel[i], held[i], p[i], plant_delay[i], duration[i], t[i]
        )


if __name__ == "__main__":
    main()
