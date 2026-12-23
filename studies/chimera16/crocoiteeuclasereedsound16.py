"""Within-observer matched comparisons of aim toward candidate event sources."""

import numpy as np
import pandas as pd
from crocoiteeuclasequilldata16 import degrees, events
from crocoiteeuclasereedscore16 import CLOCKS, OUT, load, path, score, units


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    live = a["live"]
    i = np.arange(10)
    enemy = live[:, :, None] & live[:, None, :] & (i[:, None] // 5 != i // 5)
    for h in CLOCKS[1:]:
        hold = a["ok"] & a[str(h) + "_valid"]
        m = np.searchsorted(z["off"], h // 2)
        end = np.searchsorted(z["off"], h)
        x = z["x"][s, m]
        dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
        center = degrees(x)

        # Freeze positions at midpoint. Only the observer's view direction changes.
        def angle(j, x=x):
            y = x.copy()
            y[:, :, 3:5] = z["x"][s, j, :, 3:5]
            return degrees(y)

        before, after = angle(4), angle(end)
        ray = z["view"][s, m - 1]
        later = z["view"][s, end - 1]
        candidate = (
            enemy & hold[:, None, None] & (x[:, :, 14, None] <= 0) & (dist < 1800) & (center > 5) & (center < 140)
        )
        signals = {name: count(name, h // 2 - 16, h // 2) > 0 for name in ("shot", "step", "give")}
        for event in ("shot", "step"):
            flag = signals[event][:, None, :]
            shooter = b["killer"][:, None] == i
            ok = (
                candidate & ~shooter[:, None, :] & ~shooter[:, :, None] & ~ray & ~z["view"][s, 3] & ~z["view"][s, m - 2]
            )
            ok &= (z["x"][s, 4, :, 14, None] <= 0) & (z["x"][s, end, :, 14, None] <= 0)
            if event == "step":
                ok &= ~(signals["shot"] | signals["give"])[:, None, :]
            u, v, w = np.where(ok & flag)
            diff = np.abs(center[u, v] - center[u, v, w, None])
            gap = np.abs(dist[u, v] - dist[u, v, w, None])
            same = ray[u, v] == ray[u, v, w, None]
            valid = ok[u, v] & ~signals[event][u] & same & (diff <= 12) & (gap <= 240)
            take = valid.any(1)
            j = np.where(valid, diff + gap / 20, np.inf).argmin(1)[take]
            u, v, w = u[take], v[take], w[take]
            assert (w != j).all()
            hidden = ~ray[u, v, w]
            unseen = hidden & ~later[u, v, w] & ~later[u, v, j]
            noseen = unseen & ~z["view"][s, end - 2][u, v, w] & ~z["view"][s, end - 2][u, v, j]
            quiet = count("shot", -16, 0) == 0
            onset = quiet[u, w] & quiet[u, j]
            near = dist[u, v, w] < 1000
            masks = dict(all=u >= 0, blocked=noseen, near=near, far=~near, onset=onset, clearonset=noseen & onset)

            groups = units(dict(r=ids), r[u], masks)

            def measure(k, u=u, v=v, before=before, after=after, center=center, dist=dist, later=later):
                at = (u, v, k)
                post = center[at] - after[at]
                pre = before[at] - center[at]
                return np.c_[center[at], dist[at], pre, post, post - pre, post >= 5, later[at], a["y"][u, k]]

            score(
                rows,
                d,
                groups,
                "paired",
                event + str(h),
                dict(source=measure(w), other=measure(j)),
                ["angle", "distance", "before", "after", "change", "turn5", "line", "victim"],
                "other",
            )
            print(h, event, len(u), unseen.sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasereedsound.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
