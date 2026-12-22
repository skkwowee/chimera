"""Malachite. First qualifying quiet-helper replay question per round.

Strict development at the wound. Lists overlap. For turn-side
forecasts require a single off-axis anonymous gun sector. Delayed
hit requires first damage after +64 and by +128. Trades require
survival. Lead measures time to outcome, not action onset.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from malachiteorient16 import OUT, load, read, tasks, truth


def questions(z, p):
    q = tasks(p)
    toward = q["turn"][np.arange(len(p)), np.where(z["sign"] > 0, 1, 2)]
    return dict(turn=toward, center=q["center"], fire=q["fire"], hit=q["hit"], late=q["late"], trade=q["trade"])


def lists():
    z = load()
    p = questions(z, read(z, "strict", "mirror"))
    q = questions(z, read(z, "strict", "unsigned"))
    y = questions(z, truth(z))
    for k, cut in [("turn", 0.28), ("center", 0.12), ("fire", 0.35), ("hit", 0.18), ("late", 0.07), ("trade", 0.065)]:
        mask = z["flank"] if k == "turn" else np.ones(len(z["r"]), bool)
        chosen = first(z["r"], z["tick"], p[k], mask & (p[k] >= cut))
        assert len(chosen) > 0
        good = y[k][chosen] > 0
        yield z, p, q, k, cut, mask, chosen, good


def main():
    rows = []
    for z, p, q, k, cut, m, idx, good in lists():
        eligible = len(np.unique(z["r"][m]))
        i = idx[good]
        event = z[dict(turn="lead", center="late", fire="shot", hit="hit", late="hit", trade="killed")[k]][i]
        assert (event <= 128).all() and len(event)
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
                unsigned=q[k][idx].mean(),
                observed=good.mean(),
                median=np.median(event) / 64,
                half=(event >= 32).sum(),
                second=(event >= 64).sum(),
                shot_half=((z["shot"][i] >= 32) & (z["shot"][i] <= 128)).sum(),
                won=z["win"][i].sum(),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "malachitecalls.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
