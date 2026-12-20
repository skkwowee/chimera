"""Descriptive torso exposure and same-shooter teammate returns on quiet sides.
Unit is a living directed enemy pair. Require a unique first firearm damage
edge in the entire window to credit a hit, so no earlier reverse hit can
hide a later reply. Include no-hit and tied windows in pair denominators.
Replies are measured after that first hit through round end, up to 128 ticks.
Static rays and +0.5 s projections ignore FOV, smoke, flash and awareness.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts
from social16 import peer_index


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n, -1]
    live = h[:, :, 5] > 0
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1]
    b = np.flatnonzero((live.reshape(n, 2, 5).sum(2) >= 2).all(1) & ~shot.any(1))
    assert len(b) == 8854
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    x, i, j = np.where(live[b, :, None] & live[b, None, :] & enemy)
    r = b[x]
    static = np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1, :, :, 0]
    projected = np.load(OUT / "projectray-local.npy", mmap_mode="r")[:n, :, :, 0, 1]
    current = static[r, i, j]
    forward = projected[r, i, j]
    geometry = np.select([current & forward, current, forward], ["open", "closing", "new"], default="blocked")
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    a = r[:, None]
    partner = live[a, mates]

    def cover(ray, target):
        return ray[a, mates, target[:, None]] & partner

    support = cover(projected, i)
    now = cover(static, i)
    wrong = cover(projected, peer_index(live)[r, i])
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :, :, 0]
    ticks = np.where(gun > 0, gun, 999)
    t = ticks.min((1, 2))
    valid = (t <= 192) & ((ticks == t[:, None, None]).sum((1, 2)) == 1)
    first = valid[r] & (ticks[r, i, j] == t[r])
    assert first.sum() == valid[b].sum()
    stop = round_limits(dev)
    assert (gun <= stop[:, None, None]).all()
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    bands = dict(
        projected=support.any(1),
        static=now.any(1),
        wrong=wrong.any(1),
        change=np.select(
            [support.any(1) & now.any(1), support.any(1), now.any(1)],
            ["both", "projected_only", "static_only"],
            default="none",
        ),
    )
    for geom in np.unique(geometry):
        for axis, groups in bands.items():
            for group in np.unique(groups):
                m = (geometry == geom) & (groups == group)
                if not m.any():
                    continue
                u = np.flatnonzero(first & m)
                lag = ticks[r[u, None], mates[u], i[u, None]] - t[r[u], None]
                assert (lag > 0).all()
                row = dict(
                    geometry=geom,
                    axis=axis,
                    group=group,
                    pairs=m.sum(),
                    windows=np.unique(r[m]).size,
                    rounds=np.unique(rd[r[m]]).size,
                    first=len(u),
                    first_rate=first[m].mean(),
                    median_hit_s=np.median(t[r[u]]) / 64 if len(u) else np.nan,
                    allies=partner[m].sum(1).mean(),
                    victim_ct=(j[m] >= 5).mean(),
                )
                for dt in (32, 64, 128):
                    ret = lag <= dt
                    row[f"returns{dt}"] = ret.any(1).sum()
                    row[f"rate{dt}"] = ret.any(1).mean() if len(u) else np.nan
                    row[f"covered{dt}"] = (ret & support[u]).any(1).sum()
                    row[f"short{dt}"] = (stop[r[u]] - t[r[u]] < dt).sum()
                rows.append(row)
    out = pd.DataFrame(rows)
    assert (out.groupby("axis")["first"].sum() == valid[b].sum()).all()
    out.to_csv(OUT / "gapreturn.csv", index=False)
    print(out.query("geometry=='new' or (geometry=='open' and axis=='projected')").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
