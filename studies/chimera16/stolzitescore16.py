"""Stolzite. Score first and repeated held-bomb forecasts on development."""

import numpy as np
import pandas as pd
from stolzitenet16 import FILE, outcomes
from wulfeniteaudit16 import groups
from wulfenitesplit16 import REF, baseline, development, g, load, m, read, subsets


def cohort(z, w, d):
    keep, y, _ = outcomes(z, w, d)
    ix = np.flatnonzero(keep)
    b = {k: z[k][ix] for k in ("r", "t", "u", "first", "win")}
    holder, masks = groups(z, w, ix)
    panels = subsets(b)
    panels.update({k: np.flatnonzero(v) for k, v in masks.items() if k in ("other", "still")})
    panels["actor"] = np.flatnonzero(b["u"] == holder)
    return ix, y, b, panels, holder


def report(path, name, pairs):
    z, _, arms = read(path)
    d = development()[0]
    w = load(z)
    ix, truth, b, panels, _ = cohort(z, w, d)
    meta = d.iloc[b["r"]].reset_index(drop=True)
    rows = []
    with np.load(REF) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(z[k], f[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            scores = {}
            ref = baseline(z, w, f, split, cv)[ix]
            for key, p in arms.items():
                if not key.startswith(split + "_"):
                    continue
                v = np.c_[p[:, :3], p[:, 3], (ref + p[:, 3]) / 2]
                scores[key.split("_")[1]] = (v - truth[:, [0, 1, 2, 2, 2]]) ** 2
            print(split, scores["full"].mean(0))
            for scope, i in panels.items():
                for a, c in pairs:
                    if a in scores and c in scores:
                        g.summarize(
                            rows,
                            meta.iloc[i],
                            "brier",
                            split,
                            scope,
                            a + "_vs_" + c,
                            ["loss", "plant", "direct", "via", "blend"],
                            scores[a][i],
                            scores[c][i],
                        )
                v = scores["full"]
                old = ((ref - truth[:, 2]) ** 2)[:, None]
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "win",
                    split,
                    scope,
                    "full",
                    ["direct_vs_via", "count_vs_via", "count_vs_blend"],
                    np.c_[v[:, 2], old, old][i],
                    v[i][:, [3, 3, 4]],
                )
    pd.DataFrame(rows).to_csv(m.OUT / (name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    report(FILE, "stolzitescore", [(k, "full") for k in ("base", "guard", "local", "fight", "wrong", "direct")])
