"""Hold the shot fixed when comparing listeners. Score subsequent interaction risk."""

import numpy as np
import pandas as pd
from bulletdodge16 import data
from history16 import OUT, load_forecasts
from mutual16 import I, J, targets
from mutualmotionscore16 import main as score


def matched():
    d = data()
    near = d[d.angle <= 5]
    away = d[(d.angle > 10) & (d.angle <= 90)]
    z = near.merge(
        away, on=["event", "seen", "blocked", "pre_fire", "moving", "prestop", "pre_hit"], suffixes=("_n", "_a")
    )
    rows = []
    for k, scale in dict(broad=[600, 60, 100], tight=[350, 35, 55]).items():
        diff = np.column_stack([abs(z[t + "_n"] - z[t + "_a"]) for t in ["dist", "aim", "speed"]]) / scale
        z["cost"] = (diff**2).sum(1)
        m = z[diff.max(1) <= 1].sort_values("cost").drop_duplicates("event")
        for name, g in dict(all=m, blocked=m[m.blocked], scored=m[m.scored_n], extra=m[~m.scored_n]).items():
            rows.append(
                dict(
                    mode=k,
                    group=name,
                    pairs=len(g),
                    series=g.series_n.nunique(),
                    prior=g.pre_fire.mean(),
                    aligned=g.post_fire_n.mean(),
                    away=g.post_fire_a.mean(),
                    hit_aligned=g.post_hit_n.mean(),
                    hit_away=g.post_hit_a.mean(),
                    stop_aligned=g.stop_n.mean(),
                    stop_away=g.stop_a.mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "bulletsame.csv", index=False)


def main():
    matched()
    score("bulletrace", ("uniform", "meta", "pose", "shot"))
    n = len(load_forecasts()[0])
    z = np.load(OUT / "bulletray-local.npz")
    r, e = z["r"], z["e"]
    close = (r < n) & z["ok"] & (z["angle"] <= 5) & (z["meta"][:, 0] == 0)
    rows = []
    y = targets()[:n]
    for split in ("maps", "teams"):
        for k, p in dict(np.load(OUT / f"bulletrace-{split}-local.npz")).items():
            for name, m in dict(
                all=close, clear=close & z["clear"], blocked=close & ~z["clear"], recent=close & (z["lag"] < 32)
            ).items():
                ix = r[m]
                a, b = I[e[m]], J[e[m]]
                # Among the potential target's ten incident edges, select both directions for this shooter.
                direction = np.stack([a % 5, 5 + a % 5], 1)

                def pair(buf, ix=ix, b=b, direction=direction):
                    prob = buf[ix[:, None], b[:, None], direction]
                    return np.c_[prob, 1 - prob.sum(1)]

                actual = pair(y)
                pred = pair(p)
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        group=name,
                        pairs=len(ix),
                        outgoing=actual[:, 0].mean(),
                        incoming=actual[:, 1].mean(),
                        pred_out=pred[:, 0].mean(),
                        pred_in=pred[:, 1].mean(),
                        brier=((pred - actual) ** 2).sum(1).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "bulletpair.csv", index=False)


if __name__ == "__main__":
    main()
