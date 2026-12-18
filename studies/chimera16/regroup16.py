"""After a damage exchange, does moving toward a teammate predict survival when ahead?"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1][:n]
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    count = live.reshape(n, 2, 5).sum(2)
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:-1].any(1)
    seen = np.load(OUT / "pastview-local.npz")["possible"][:n]
    active = (contact | contact.transpose(0, 2, 1)) & live[:, None, :]
    r, a = np.where((active.sum(2) == 1) & live & (count[:, side] >= 2))
    b = active[r, a].argmax(1)
    assert (side[a] != side[b]).all()
    adv = count[r, side[a]] - count[r, side[b]]
    pos = h[:, :, :, :3]
    ally = live[r] & (side == side[a, None]) & (np.arange(10) != a[:, None])
    dist = np.linalg.norm(pos[r, -2] - pos[r, -2, a, None], axis=-1)
    c = np.where(ally, dist, np.inf).argmin(1)

    def movement(t, u, v):
        fixed = pos[r, t, v]
        return np.linalg.norm(fixed - pos[r, t, u], axis=1) - np.linalg.norm(fixed - pos[r, t + 1, u], axis=1)

    when = np.load(OUT / "outcomes-local.npz")["when"][r, a]
    dead = (when > 0) & (when <= 128)
    p = np.load(OUT / "fallcredit-maps-local.npz")["pred"][r]
    residual = (dev.win.to_numpy()[r] - p) * np.where(a < 5, 1, -1)
    both = seen[r, -2, a, b] & seen[r, -1, a, b]
    rows = []
    for label, subset in [("all", r >= 0), ("both", both), ("lost", seen[r, -2, a, b] & ~seen[r, -1, a, b])]:
        for mode, gain in [("actor", movement(-2, a, c)), ("ally", movement(-2, c, a)), ("prior", movement(-6, a, c))]:
            for name, mask in [("ahead", adv > 0), ("even", adv == 0), ("behind", adv < 0)]:
                for close in [True, False]:
                    use = subset & mask & ((gain >= 25) == close)
                    if not use.any():
                        continue
                    rows.append(
                        dict(
                            subset=label,
                            mode=mode,
                            state=name,
                            closing=close,
                            actors=use.sum(),
                            series=dev.series.iloc[r[use]].nunique(),
                            deaths=dead[use].sum(),
                            rate=dead[use].mean(),
                            residual=residual[use].mean(),
                            hp=h[r, -1, a, 5][use].mean(),
                            distance=dist[np.arange(len(r)), c][use].mean(),
                        )
                    )
    t = pd.DataFrame(rows)
    assert t[t.subset == "all"].actors.sum() == 3 * len(r)
    print(t[(t["mode"] == "actor") | (t.state.eq("ahead") & t.subset.eq("all"))].round(3).to_string(index=False))
    t.to_csv(OUT / "regroup.csv", index=False)


if __name__ == "__main__":
    main()
