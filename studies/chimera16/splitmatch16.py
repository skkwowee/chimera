"""Match projected exposure before recent contact at comparable attacker approach distances."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from scipy.optimize import linear_sum_assignment
from splitdanger16 import design
from splitpaths16 import features


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix, ct, _, sole, j, quiet, _ = design(d, h)
    use = np.flatnonzero(sole & (ix < n) & quiet[np.arange(len(j)), j])
    r = ix[use]
    target = j[use] + 5
    pressure = features(ix)["joint"][use, j[use], 5] > 0
    assert pressure.sum() == 74
    s = h[r, -1]
    t = s[:, :5, 5] > 0
    dist = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[r, -1, :5, target, 3]
    near = np.where(t, dist, np.inf).min(1)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :5, 0].argmax(1)
    carry = np.load(OUT / "forkpath-local.npz")["dist"][r, :, -1, c, 0].min(1)
    now = np.arange(len(r))
    hp = s[now, target, 5]
    gear = s[now, target, 7]
    x = np.c_[near, carry, hp, gear, d.seconds.to_numpy()[r], ct[use].sum(1), t.sum(1)]
    limit = np.array([300, 600, 30, 1800, 30, 1, 1])
    when = np.load(OUT / "outcomes-local.npz")["when"][r, target]
    died = (when > 0) & (when <= 192)
    assert died[pressure].sum() == 15
    f = d.iloc[r]
    ids = pd.factorize(pd.MultiIndex.from_frame(f[["series", "demo", "round"]]))[0]
    a = np.flatnonzero(pressure)
    b = np.flatnonzero(~pressure)
    gap = abs(x[a, None] - x[b]) / limit
    for_map = f["map"].to_numpy()
    rows = []
    for same in (False, True):
        for scale in (0.75, 1.0, 1.5):
            ok = (gap.max(2) <= scale) & (ids[a, None] != ids[b])
            if same:
                ok &= for_map[a, None] == for_map[b]
            i, k = linear_sum_assignment(np.where(ok, gap.sum(2), 10000))
            valid = ok[i, k]
            left, right = a[i[valid]], b[k[valid]]
            rows.append(
                dict(
                    same_map=same,
                    scale=scale,
                    pairs=len(left),
                    exposed=died[left].sum(),
                    control=died[right].sum(),
                    exposed_only=(died[left] & ~died[right]).sum(),
                    control_only=(~died[left] & died[right]).sum(),
                    exposed_near=near[left].mean(),
                    control_near=near[right].mean(),
                    exposed_carrier=carry[left].mean(),
                    control_carrier=carry[right].mean(),
                    series=f.series.iloc[left].nunique(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "splitmatch.csv", index=False)


if __name__ == "__main__":
    main()
