"""Onyx. First qualifying helper per round on strict development.

Forecast at tick +38. Lead starts there and ends at each event,
with first shot separately measured. Outcomes stop at +128.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from onyxscore16 import OUT, load, read, tasks, truth


def questions(z, p):
    return tasks(p)


def lists():
    z = load()
    p = questions(z, read(z, "strict", "align"))
    q = questions(z, read(z, "strict", "blind"))
    y = questions(z, truth(z))
    for k, cut in [("view", 0.10), ("center", 0.05), ("fire", 0.32), ("hit", 0.14), ("late", 0.09), ("trade", 0.05)]:
        mask = np.ones(len(z["r"]), bool)
        chosen = first(z["r"], z["tick"], p[k], mask & (p[k] >= cut))
        assert len(chosen) > 0
        good = y[k][chosen] > 0
        yield z, p, q, k, cut, mask, chosen, good


def main():
    rows = []
    for z, p, q, k, cut, m, idx, good in lists():
        eligible = len(np.unique(z["r"][m]))
        i = idx[good]
        event = z[dict(view="view", center="late", fire="shot", hit="hit", late="hit", trade="killed")[k]][i]
        assert (event <= 128).all() and len(event)
        event = event - 38
        rows.append(
            dict(
                task=k,
                threshold=cut,
                eligible=eligible,
                calls=len(idx),
                coverage=len(idx) / eligible,
                hits=good.sum(),
                miss=(~good).sum(),
                expected=p[k][idx].mean(),
                blind=q[k][idx].mean(),
                observed=good.mean(),
                median=np.median(event) / 64,
                half=(event >= 32).sum(),
                second=(event >= 64).sum(),
                shot_half=((z["shot"][i] >= 70) & (z["shot"][i] <= 128)).sum(),
                won=z["win"][i].sum(),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "onyxcalls.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
