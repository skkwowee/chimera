"""Incoming damage when a new solo observer is exposed to a second opponent."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts


def main():
    n = len(load_forecasts()[0])
    _, h, _, _ = development()
    h = h[:n, -5:]
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n, -5:]
    ray = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, -5:].any(-1)
    guns = np.load(OUT / "fireclock-local.npz")["counts"][:n] > 0
    hp = h[:, :, :, 5]
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    active = seen & enemy & (hp[:, :, :, None] > 0) & (hp[:, :, None, :] > 0)
    cnt = active.sum(2)
    r, t, j = np.where((cnt[:, :-1] == 0) & (cnt[:, 1:] == 1))
    t += 1
    i = active[r, t, :, j].argmax(1)
    rivals = enemy[i] & (hp[r, t] > 0) & (np.arange(10) != j[:, None])
    keep = rivals.any(1)
    r, t, j, i, rivals = [z[keep] for z in (r, t, j, i, rivals)]
    x = h[r, t]
    dist = np.linalg.norm(x[:, :, :3] - h[r, t, i, None, :3], axis=2)
    k = np.where(rivals, dist, np.inf).argmin(1)
    ids = np.arange(len(k))
    aim = degrees(x)
    cover = active[r, t, k, i] & (aim[ids, k, i] <= 20)
    other = active[r, t, k].copy()
    other[ids, i] = False
    diverted = (other & (aim[ids, k] <= 20)).any(1) & guns[r, t - 1, k]
    line = ray[r, t, k, i]
    assert (line[cover]).all()
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:] > 0
    next_hit = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    damage = np.concatenate([prior, ((next_hit > 0) & (next_hit <= 32))[:, None]], 1)
    rows = []
    for name, m in dict(all=ids >= 0, close=dist[ids, k] <= 1000, clean=~prior[r, t - 1, :, i].any(1)).items():
        for mode, flag in dict(
            blocked=~line, aimed=cover, elsewhere=line & ~cover & diverted, remaining=line & ~cover & ~diverted
        ).items():
            use = m & flag
            rows.append(
                dict(
                    sample=name,
                    rival=mode,
                    n=use.sum(),
                    distance=dist[ids, k][use].mean(),
                    hit=damage[r, t, k, i][use].sum(),
                    any_hit=damage[r, t, :, i].any(1)[use].sum(),
                    outgoing=damage[r, t, i, j][use].sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "peekangle.csv", index=False)


if __name__ == "__main__":
    main()
