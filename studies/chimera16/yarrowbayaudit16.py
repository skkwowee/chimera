"""Yarrowbay. Freeze Xylia, change sampling and listener controls.

All clock scores average living outside players first. Keep clocks
with no contact. Tabulate role confusion descriptively. A player
observation can recur across clocks and is not independent.
"""

import numpy as np
import pandas as pd
from xyliareact16 import LABEL as coarse
from xyliareact16 import path as old
from yarrowbaycoarse16 import TEST
from yarrowbaycoarse16 import path as control
from yarrowbayscore16 import FILE, LABEL, OUT, bootstrap, development, outside, read


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(coarse) as f:
        v = dict(f)
    with np.load(LABEL) as f:
        y = dict(f)
    m = outside(t)
    w = m / m.sum(1, keepdims=True)
    stat = bootstrap(development()[0], t["r"])
    rows = []
    for key in ("joint", "solo", "nosound", *TEST, "chain"):
        if key == "chain":
            q = read(t, "strict", key)
            turn, name = q["turn"], q["named"]
        else:
            with np.load((control if key in TEST else old)("strict", key)) as f:
                np.testing.assert_array_equal(t["e"], f["e"])
                p = f["pred"][:, 541:].astype(float).reshape(-1, 10, 40)
            turn = p[..., 31:35]
            name = p[..., :30].reshape(-1, 10, 5, 6).sum(-1)
        if key == "joint":
            ref = {}
        for tick, b in ((16, v), (4, y)):
            errors = {
                "turn": ((np.eye(4)[b["turn"]] - turn) ** 2).sum(-1),
                "named": ((np.eye(6)[b["opp"]] - np.concatenate([name, 1 - name.sum(-1, keepdims=True)], -1)) ** 2).sum(
                    -1
                ),
                "line": (name.sum(-1) - (b["opp"] < 5)) ** 2,
            }
            for task, value in errors.items():
                score = (w * value).sum(1)
                if key == "joint":
                    ref[tick, task] = score
                    continue
                base = ref[tick, task]
                rows.append(
                    dict(
                        step=tick,
                        test=key,
                        task=task,
                        n=len(score),
                        xylia=base.mean(),
                        score=score.mean(),
                        **stat(base - score),
                    )
                )
    for label, idx in dict(outside=m, all=t["live"]).items():
        for a in range(4):
            mask = idx & (y["turn"] == a)
            for j in range(4):
                use = mask & (y["pair"] == j)
                if not use.any():
                    continue
                rows.append(
                    dict(
                        step=4,
                        test=label,
                        task="counts",
                        shot=a,
                        harm=j,
                        n=int(use.sum()),
                        previous=int(y["before"][use].any(-1).sum()),
                        coarse=int((v["opp"][use] < 5).sum()),
                        switched=int(((v["opp"][use] < 5) & (v["opp"][use] != y["opp"][use])).sum()),
                        secure=int((y["fate"][use] == 1).sum()),
                    )
                )
    print(pd.DataFrame(rows).tail(10).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "yarrowbayaudit.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
