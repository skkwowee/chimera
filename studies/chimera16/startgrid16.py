"""First displacement among near-stationary teammates at preplant cutoffs.

All living slots with <60 units over the two latest half-seconds.
No site distance restriction. First crossing of 100 displacement units
within two seconds is a start. Qualify only on frames where the player
is alive. A missing successor gives no observed start, and we separately
audit clocks with a known successor. Neither ending nor death is a filter.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from stagekit16 import data, still


def outcomes(h, g, t):
    i = t["r"]
    a = t["after"]
    ok = a >= 0
    # 5 s successor includes ten half-second steps since forecast.
    f = h[np.maximum(a, 0), -10:]
    z = f[..., :3] - h[i, -1, None, :, :3]
    alive = (f[..., 5] > 0) & ok[:, None, None]
    dist = np.linalg.norm(z, axis=3) * alive
    reach = dist >= 100
    first = np.where(reach.any(1), reach.argmax(1) + 1, 11)
    early = first <= 4
    far = dist.max(1) >= 300
    end = dist[:, -1] >= 300
    np.testing.assert_array_equal(alive[:, -1], t["survives"])
    assert not (early & ~g["live"]).any()
    return dict(first=first, early=early, far=far, end=end, ok=ok, dist=dist)


def pair(s, side):
    j, k = np.triu_indices(5, 1)
    j, k = j + 5 * side, k + 5 * side
    i, v = np.where(s[:, j] & s[:, k])
    return i, j[v], k[v]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    s = still(g)
    z = outcomes(h, g, t)
    np.savez(OUT / "startgrid-local.npz", r=r, slow=s, **z)
    rows = []
    for side in (0, 1):
        sl = slice(5 * side, 5 * side + 5)
        i, j, k = pair(s, side)
        for name, m in dict(all=r >= 0, core=r < n, extra=r >= n, linked=z["ok"], missing=t["missing"]).items():
            at = s[m, sl]
            eligible = at.sum(1) >= 2
            a = z["early"][m, sl] & at
            first = z["first"]
            both = z["early"][i, j] & z["early"][i, k] & m[i]
            close = np.linalg.norm(h[r[i], -1, j, :3] - h[r[i], -1, k, :3], axis=1) <= 700
            same = abs(first[i, j] - first[i, k]) <= 1
            two = a.sum(1) >= 2
            rows.append(
                dict(
                    side=["T", "CT"][side],
                    pool=name,
                    windows=m.sum(),
                    linked=z["ok"][m].sum(),
                    slots=at.sum(),
                    starts=a.sum(),
                    immediate=((first[m, sl] == 1) & at).sum(),
                    far=(z["far"][m, sl] & at).sum(),
                    end=(z["end"][m, sl] & at).sum(),
                    early_end=(z["end"][m, sl] & a).sum(),
                    candidates=eligible.sum(),
                    group=two.sum(),
                    pairs=m[i].sum(),
                    both=both.sum(),
                    together=(both & same).sum(),
                    close=(m[i] & close).sum(),
                    close_both=(both & close).sum(),
                    both_end=(both & z["end"][i, j] & z["end"][i, k]).sum(),
                    both_site=(both & t["aim"][i, j] & t["aim"][i, k]).sum(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "startgrid.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
