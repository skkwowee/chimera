"""Lavender. Do the auxiliary forecasts learn who will react?
Each task includes the probability a defuse starts. No touch maps
to no activity for these targets. Compare the same probabilities
rotated among living teammates or replaced with the team mean.
This conserves team totals for each event. Swap learns with
rotated additional targets instead. Use a separate comparison for
normal two-second activity, path quality and round outcomes.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from lavenderbank16 import labels
from lavenderbound16 import path as bounded
from lavendernet16 import SPLITS, data
from lavenderrace16 import MAIN, OUT, TEST, path
from lavenderscore16 import bootstrap, compare, decode, development, panels, rate, read

TASK = ("survive", "shoot_before", "hurt_before", "shoot_after", "die_after")


def actors(z, i, a, y):
    live = z["live"][i]
    assert not a[~live].any()
    return {task: ((a[:, :, k] - y[i, :, k]) ** 2 * live).sum(1) / live.sum(1) for k, task in enumerate(TASK)}


def main():
    z = data()
    y = labels(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        i, model = read(z, s, "condition")
        pool = {"condition": rate(z, i, model)}
        keys = MAIN + (TEST if s == "strict" else ())
        alt = ("bound", "isolate") if s == "strict" else ("bound",)
        for key in keys + alt:
            with np.load((bounded if key in alt else path)(s, key)) as f:
                for col, expected in (("idx", i), ("tick", z["tick"][i]), ("r", z["r"][i])):
                    np.testing.assert_array_equal(f[col], expected)
                pred = f["pred"].astype(float)
            aux = pred[:, 151:-1].reshape(-1, 10, 10)
            p = decode(pred[:, :151], aux[:, :, :5], pred[:, -1])
            pool[key] = rate(z, i, p)
            a = aux[:, :, 5:]
            pool[key].update(actors(z, i, a, y))
            if key in alt:
                enter = 1 - p["dist"][:, 150]
                who = p["p"].sum((2, 3, 4))
                contest = p["p"][:, :, :, 1].sum((1, 2, 3))
                assert (a[:, :, :3] <= enter[:, None, None] + 2.0e-6).all()
                assert (a[:, :5, 0] <= contest[:, None] + 2.0e-6).all()
                assert (a[:, 5:, 0] + 2.0e-6 >= who).all()
                assert (a[:, :, 3:] <= a[:, :, :1] + 2.0e-6).all()
            if key in ("race", "bound"):
                live = z["live"][i]
                other = a[np.arange(len(i))[:, None], rotate(live)] * live[:, :, None]
                teams = a.reshape(-1, 2, 5, 5).sum(2)
                equal = (teams / live.reshape(-1, 2, 5).sum(2)[:, :, None]).repeat(5, axis=1) * live[:, :, None]
                for name, q in [("rotate", other), ("equal", equal)]:
                    np.testing.assert_allclose(teams, q.reshape(-1, 2, 5, 5).sum(2), atol=1.0e-9)
                    pool[key + "_" + name] = actors(z, i, q, y)
                if key == "bound":
                    continue
                base = dict(pool[key])
                for k in TASK:
                    del base[k]
                pool["race_base"] = base
        compare(
            d,
            z,
            i,
            s,
            pool,
            [("race_base", "condition")]
            + [("race", k) for k in keys[1:]]
            + [("bound", ref) for ref in ("race",) + alt[1:]],
            rows,
        )
        for scope, b in panels(z, i).items():
            stat = bootstrap(d, z["r"][i[b]])
            for key in ("race", "bound"):
                for name in ("rotate", "equal"):
                    ref = key + "_" + name
                    for task in TASK:
                        old, new = pool[ref][task][b], pool[key][task][b]
                        rows.append(
                            dict(
                                split=s,
                                scope=scope,
                                task=task,
                                model=key,
                                ref=ref,
                                n=len(b),
                                base=old.mean(),
                                score=new.mean(),
                                **stat(old - new),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "lavenderactor.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
