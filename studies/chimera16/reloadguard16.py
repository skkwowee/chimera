"""Ally readiness and threat around sampled firearm reload starts.

Restrict to the first 0→1 reload flag between successive active guns of
the same broad class, with a sample before and after. Hold nearest enemy
and initial nearby teammates fixed. Damage splits use onset information.
Half-second samples miss short reloads, cancellations and gun switches.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    _, h, _, _ = development()
    x = h[:n, -5:]
    live = x[..., 5] > 0
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:n].transpose(3, 0, 1, 2)
    ready = (item >= 4) & (ammo > 0) & (reload == 0) & live
    rise = (reload[:, :-2] == 0) & (reload[:, 1:-1] == 1) & (item[:, 1:-1] >= 4) & (item[:, :-2] == item[:, 1:-1])
    r, j = np.where(rise.any(1))
    t = rise[r, :, j].argmax(1) + 1
    side = np.arange(10) // 5
    dist = np.linalg.norm(x[r, t, :, :3] - x[r, t, j, None, :3], axis=2)
    allies = (side == side[j, None]) & (np.arange(10) != j[:, None]) & live[r, t]
    enemies = (side != side[j, None]) & live[r, t]
    nearest = np.where(enemies, dist, np.inf).argmin(1)
    a = np.arange(len(j))
    valid = enemies.any(1) & allies.any(1)
    close = allies & (dist <= 750)
    threat = dist[a, nearest] <= 1000
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:]

    def snapshot(offset):
        time = t + offset
        armed = ready[r, time] & close
        aim = degrees(x[r, time])[a, :, nearest] <= 20
        active = live[r, time, nearest]
        target = armed & aim & active[:, None]
        incoming = view[r, time, :, j] & (side != side[j, None]) & ready[r, time]
        cover = (view[r, time] & armed[:, :, None] & incoming[:, None, :]).any((1, 2))
        return dict(
            ready=armed.any(1),
            aim=target.any(1),
            sight=(target & view[r, time, :, nearest]).any(1),
            danger=incoming.any(1),
            guard=cover,
            uncovered=incoming.any(1) & ~cover,
        )

    pre, on, post = [snapshot(i) for i in (-1, 0, 1)]
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:] > 0
    damage = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    links = np.concatenate([prior, np.stack([(damage > 32 * i) & (damage <= 32 * (i + 1)) for i in range(3)], 1)], 1)
    old = links[r, t - 1, :, j].any(1)
    later = links[r[:, None], t[:, None] + np.arange(4), :, j[:, None]]
    next_half = later[:, 0].any(1)
    later = later.any(1)
    hit = later.any(1)
    specific = later[a, nearest]
    quiet = ~old & ~on["danger"]
    rows = []
    for scope, flag in dict(
        all=valid,
        local=valid & close.any(1),
        near=valid & threat,
        local_near=valid & close.any(1) & threat,
        quiet_local_near=valid & close.any(1) & threat & quiet,
        incoming=valid & on["danger"],
        safe=valid & ~on["danger"],
        nonempty=valid & (ammo[r, t, j] > 0),
        survive=valid & close.any(1) & threat & live[r, t + 1, j] & live[r, t + 1, nearest],
        empty=valid & (ammo[r, t, j] == 0),
    ).items():
        for label, mask in dict(
            all=valid,
            no_helper=~close.any(1),
            unready=close.any(1) & ~on["ready"],
            ready=on["ready"],
            aim=on["aim"],
            not_aimed=on["ready"] & ~on["aim"],
            sight=on["sight"],
            guard=on["guard"],
            uncovered=on["uncovered"],
        ).items():
            k = flag & mask
            if not k.any():
                continue
            rec = dict(
                scope=scope,
                group=label,
                events=k.sum(),
                windows=np.unique(r[k]).size,
                series=dev.series.iloc[r[k]].nunique(),
                distance=dist[a, nearest][k].mean(),
                prior_hits=old[k].sum(),
                half_hits=next_half[k].sum(),
                two_hits=hit[k].sum(),
                risk=hit[k].mean(),
                nearest_hits=specific[k].sum(),
                still_reloading=(reload[r[k], t[k] + 1, j[k]] == 1).mean(),
            )
            for key in pre:
                for phase, data in [("pre", pre), ("on", on), ("post", post)]:
                    rec[phase + "_" + key] = data[key][k].mean()
            rows.append(rec)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "reloadguard.csv", index=False)
    print("total", len(r))
    print(
        result[(result.group == "all") | (result.scope == "local_near") | (result.scope == "incoming")]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
