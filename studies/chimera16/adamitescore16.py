"""Adamite. Score counts, selected outcomes and resource-priced win.
Same training price across all arms. Intervals hold predictions fixed.
"""

import numpy as np
import pandas as pd
from adamitenet16 import FILE, state
from erythriteprice16 import FILE as REF
from erythriteprice16 import changes, development, fit, g, groups, law, m, read, roster


def evaluate(file, dest, comparisons):
    z, _, arms = read(file)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    core, us, them, a, b = roster(z)
    old, ammo, age, count, ago, gap = state(z)
    actor = np.arange(len(a)), z["u"]
    active = z["live"] & (count > 0)
    masks = groups(z, us, them)
    masks.update(
        low=np.flatnonzero((ammo[actor] <= 4) & (ammo[actor] > 0)),
        cross=np.flatnonzero(active.sum(1) >= 2),
        fresh=np.flatnonzero(age[:, 0] == 0),
    )
    x, y = np.indices((6, 6)).reshape(2, -1)
    obs = changes(us, them, a, b)
    hypo = changes(us[:, None], them[:, None], x, y)
    rows = []
    with np.load(REF) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cost = fit(z, cv, core, obs, hypo, [0])
            scores = {}
            for key, v in arms.items():
                if not key.startswith(split + "_"):
                    continue
                name = key.split("_")[1]
                if name == "old":
                    np.testing.assert_allclose(v, f[split + "_split"], atol=2e-6)
                p = law(v, z)
                margin = p @ np.eye(11)[y - x + 5]
                win = (p * cost).sum(1)
                scores[name] = np.c_[
                    ((p - np.eye(36)[6 * a + b]) ** 2).sum(1),
                    ((margin - np.eye(11)[5 + b - a]) ** 2).sum(1),
                    (p[:, 7] - ((a == 1) & (b == 1))) ** 2,
                    (p[:, 0] - ((a + b) == 0)) ** 2,
                    (win - z["win"]) ** 2,
                ]
            for scope, i in masks.items():
                for one, two in comparisons:
                    if one not in scores or two not in scores:
                        continue
                    g.summarize(
                        rows,
                        meta.iloc[i],
                        "brier",
                        split,
                        scope,
                        one + "_vs_" + two,
                        ["counts", "margin", "one_each", "quiet", "win"],
                        scores[one][i],
                        scores[two][i],
                    )
            print(split, {k: v.mean(0).round(7).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / dest, index=False, float_format="%.10f")


if __name__ == "__main__":
    evaluate(
        FILE,
        "adamitescore.csv",
        [
            ("old", "age"),
            ("age", "ammo"),
            ("age", "timer"),
            ("old", "family"),
            ("timer", "family"),
            ("family", "cadence"),
            ("wrong", "cadence"),
            ("old", "cadence"),
        ],
    )
