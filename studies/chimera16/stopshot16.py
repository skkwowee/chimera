"""Compare imminent shots after recent braking versus already slow players."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts
from scipy.spatial import cKDTree


def main():
    d = load_forecasts()[0]
    n = len(d)
    _, h, _, _ = development()
    s = h[:n, -1]
    z = np.load(OUT / "finepose-local.npy", mmap_mode="r")[:n, -5:]
    speed = 8 * np.linalg.norm(np.diff(z[..., :2], axis=1), axis=-1)
    shot = np.load(OUT / "nextfire-local.npy")[:n]
    quiet = np.load(OUT / "fireclock-local.npz")["counts"][:n, -1] == 0
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -1].any(1)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:n, -1].transpose(2, 0, 1)
    active = (kind >= 4) & (ammo > 0) & (reload == 0) & (z[..., 5] > 0).all(1) & quiet & ~hit
    view = np.load(OUT / "pastview-local.npz")["possible"][:n, -1]
    err = degrees(s)
    live = s[:, :, 5] > 0
    opp = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & live[:, None, :]
    view = view & opp
    aim = np.where(opp, err, 180).min(2)
    dist = np.where(opp, np.linalg.norm(s[:, None, :, :3] - s[:, :, None, :3], axis=-1), np.inf).min(2)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for limit in [40, 80]:
        r, i = np.where(active & (speed[:, -1] < limit) & np.isfinite(dist))
        lag = shot[r, i]
        fast = speed[r, -3, i] > 110
        slow = speed[r, -3, i] < 40
        x = np.c_[
            pd.factorize(d["map"])[0][r] * 2,
            i // 5 * 2,
            kind[r, i] * 2,
            view[r, i].any(1) * 2,
            s[r, i, 11] * 2,
            aim[r, i] / 10,
            dist[r, i] / 250,
            speed[r, -1, i] / 20,
        ]
        u, v = np.flatnonzero(fast), np.flatnonzero(slow)
        cost = cKDTree(x[u]).sparse_distance_matrix(cKDTree(x[v]), 1, p=np.inf, output_type="coo_matrix")
        used = np.zeros(len(i), bool)
        for k in np.argsort(cost.data):
            a, b = u[cost.row[k]], v[cost.col[k]]
            if used[a] or used[b] or rounds[r[a]] == rounds[r[b]]:
                continue
            used[a] = used[b] = True
        assert (used & fast).sum() == (used & slow).sum()
        for group, mask in dict(all=r >= 0, matched=used, visible=used & view[r, i].any(1)).items():
            for name, m in dict(brake=fast, steady=slow).items():
                sel = m & mask
                rows.append(
                    dict(
                        limit=limit,
                        group=group,
                        action=name,
                        n=sel.sum(),
                        shot8=(sel & (lag > 0) & (lag <= 8)).sum(),
                        shot32=(sel & (lag > 0) & (lag <= 32)).sum(),
                        mean_speed=speed[r[sel], -1, i[sel]].mean(),
                        mean_error=aim[r[sel], i[sel]].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "stopshot.csv", index=False)


if __name__ == "__main__":
    main()
