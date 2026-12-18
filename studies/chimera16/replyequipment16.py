"""Compare pre-cut victim equipment relative to the other living teammates.

Retrospective matched contrasts, no claim of causal value. Use each event
at most once per specification, maximizing match count before minimizing
pre-state distance. The winner is always from the victim side.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from replyedge16 import J, labels
from scipy.optimize import linear_sum_assignment


def sample():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    s = h[:n, -1]
    live = s[..., 5] > 0
    first, _ = labels(h[:, -1, :, 5] > 0)
    r, e = np.where(first[:n, :50])
    j = J[e]
    own = live[r] & (np.arange(10) // 5 == j[:, None] // 5)
    opp = live[r] & ~own
    count = own.sum(1)
    v = s[r, j, 7]
    total = (s[r, :, 7] * own).sum(1)
    avg = (total - v) / (count - 1).clip(min=1)
    p = np.load(OUT / "forkmix-teams-local.npz")["both"][r]
    f = dev.iloc[r][["series", "demo", "round", "seconds", "map"]].copy()
    f = f.assign(
        phase=s[r, 0, 13],
        side=j // 5,
        allies=count,
        enemies=opp.sum(1),
        gear=v,
        delta=v - avg,
        own_cost=total / count,
        opp_cost=(s[r, :, 7] * opp).sum(1) / opp.sum(1),
        hp=s[r, j, 5],
        own_hp=(s[r, :, 5] * own).sum(1) / count,
        opp_hp=(s[r, :, 5] * opp).sum(1) / opp.sum(1),
        win=np.where(j < 5, d.win.to_numpy()[r], 1 - d.win.to_numpy()[r]),
        pre=np.where(j < 5, p, 1 - p),
    )
    f = f[count > 1].reset_index(drop=True)
    assert len(f) == 2003
    return f


def match(f, cut, spec):
    keys = ["side", "phase", "allies", "enemies"]
    if spec == "series":
        keys.append("series")
    if spec == "map":
        keys.append("map")
    scale = dict(pre=0.1, hp=35, own_hp=25, opp_hp=25, own_cost=1250, opp_cost=1500, seconds=40)
    x = f[list(scale)].to_numpy() / np.array(list(scale.values()))
    out = []
    for _, idx in f.groupby(keys).indices.items():
        delta = f.delta.to_numpy()[idx]
        a = idx[delta >= cut]
        b = idx[delta <= -cut]
        if not len(a) * len(b):
            continue
        diff = abs(x[a, None] - x[b])
        ok = diff[..., 0] <= 1
        if spec != "forecast":
            ok &= (diff[..., 1:] <= 1).all(2)
        distance = (diff**2).sum(2)
        i, j = linear_sum_assignment(np.where(ok, distance, 1e7))
        use = ok[i, j]
        out.extend(zip(a[i[use]], b[j[use]], strict=True))
    assert len(np.unique(out)) == 2 * len(out)
    return np.asarray(out).T


def main():
    f = sample()
    print("victim vs teammate equipment", f.delta.describe().to_dict())
    rows = []
    for cut in [1, 500, 1000]:
        for spec in ["forecast", "balanced", "map", "series"]:
            a, b = match(f, cut, spec)
            for name, mask in dict(all=np.ones(len(a), bool), even=(f.allies == f.enemies).to_numpy()[a]).items():
                if not mask.any():
                    continue
                high = f.iloc[a[mask]].reset_index(drop=True)
                low = f.iloc[b[mask]].reset_index(drop=True)
                gap = high.win - low.win
                pre = high.pre - low.pre
                left, right = np.nan, np.nan
                if spec == "series":
                    assert (high.series == low.series).all()
                    clusters = (gap - pre).groupby(high.series).agg(["sum", "size"]).to_numpy()
                    g = len(clusters)
                    draw = np.random.default_rng(1515).integers(0, g, (20000, g))
                    num, den = clusters[draw].sum(1).T
                    left, right = np.quantile(num / den, [0.025, 0.975])
                rows.append(
                    dict(
                        spec=spec,
                        cut=cut,
                        scope=name,
                        pairs=len(high),
                        expensive=(f.delta >= cut).sum(),
                        cheap=(f.delta <= -cut).sum(),
                        high_gear=high.gear.mean(),
                        low_gear=low.gear.mean(),
                        high_delta=high.delta.mean(),
                        low_delta=low.delta.mean(),
                        high_win=high.win.mean(),
                        low_win=low.win.mean(),
                        gap=gap.mean(),
                        prior_gap=pre.mean(),
                        adjusted=(gap - pre).mean(),
                        lower=left,
                        upper=right,
                        series=pd.concat([high.series, low.series]).nunique(),
                        **{
                            col + "_gap": (high[col] - low[col]).mean()
                            for col in ["own_cost", "opp_cost", "hp", "own_hp", "opp_hp", "seconds"]
                        },
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "replyequipment.csv", index=False)
    print(table[table.scope == "all"].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
