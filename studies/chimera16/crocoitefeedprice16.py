"""At each live kill landmark compare direct odds to predictions
integrated over signed exact gun trades, with training-only pricing."""

import numpy as np
import pandas as pd
from crocoitecontestvalue16 import integrate
from crocoitefeedscore16 import FILE, OUT, development, first, g, norm, pack, sample, score, snapshot, units
from crocoitefrontten16 import degrees
from crocoiteonairprice16 import design


def context(z, d, h, s):
    stamp = np.full_like(s, h)
    x = z["x"][s, np.searchsorted(z["off"], h)]
    live = x[:, :, 5] > 0
    p = z["p"][s]
    idx = np.arange(len(s))
    rays = z["view"][s, np.searchsorted(z["hs"], h)]
    features = design(d, z, s, stamp, x, live, rays[:, :, :, None])
    sign = np.where(p < 5, -1.0, 1.0)
    aim = rays * np.exp(-degrees(x) / 10) * (x[:, :, 14, None] <= 0)
    killer = x[idx, p]
    other = live & (np.arange(10) // 5 != p[:, None] // 5)
    dist = np.linalg.norm(x[:, :, :3] - killer[:, None, :3], axis=2)
    threat = aim[idx, :, p]
    state = np.c_[
        killer[:, 5:8],
        killer[:, 8].clip(0, 30),
        killer[:, 9],
        killer[:, 14] > 0,
        threat.max(1),
        threat.sum(1),
        aim[idx, p].max(1),
        other.sum(1),
        np.where(other, dist, np.inf).min(1),
    ]
    return features, np.c_[features, state * sign[:, None]], sign


def main():
    z = sample()
    d = development()[0]
    rows = []
    n = len(z["r"])
    with np.load(FILE) as f:
        base = snapshot(f, 0)
        for h in (0, 16, 32):
            a = snapshot(f, h)
            alive = pack(a, np.ones(len(a["q"])), n)
            mask = alive.any(1)
            s = np.flatnonzero(mask)
            x, enriched, sign = context(z, d, h, s)
            hit = pack(a, a["y"][:, 0], n)[s].sum(1)
            y = d.win.to_numpy()[z["r"][s]].astype(float)
            ids, r = np.unique(z["r"][s], return_inverse=True)
            init = first(r, z["t"][s], s >= 0, s * 0)
            early = np.zeros(len(s), bool)
            early[init] = True
            first_death = (z["x"][s, 3, :, 5] > 0).sum(1) == 10
            plan = units(dict(r=ids), r, dict(all=s >= 0, first=early, opening=early & first_death))
            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                risk = {
                    k: norm(pack(a, a[split + "_" + k][:, 0], n))[s].sum(1)
                    for k in ("full", "direct", "mute", "stale", "static")
                }
                if h:
                    risk["frozen"] = norm(pack(base, base[split + "_full"][:, 0], n) * alive)[s].sum(1)
                for name, mat in (("board", x), ("pressure", enriched)):
                    direct, table = integrate(mat, y, (tr[:, s], te[:, s]), (1 + sign * hit).astype(int), 3)
                    diff = table[np.arange(len(s)), (1 + sign).astype(int)] - table[:, 1]
                    pred = {k: table[:, 1] + v * diff for k, v in risk.items()}
                    pred.update(plain=direct, zero=table[:, 1], blend=(pred["full"] + direct) / 2)
                    score(
                        rows,
                        d,
                        plan,
                        split,
                        name + str(h),
                        {k: ((v - y) ** 2)[:, None] for k, v in pred.items()},
                        ["win"],
                        "full",
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
