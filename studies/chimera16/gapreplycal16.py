"""Chronological spectator alerts for a second opposing kill, in either direction.
One per round at first threshold crossing. Count timing to the initial
and following kills separately. The score never selects a realized opener.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapreplychain16 import labels
from history16 import OUT, development


def main():
    d, h, _, _ = development()
    _, _, reply = labels(h)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    t = d.seconds.to_numpy()
    delay = np.load(OUT / "outcomes-local.npz")["when"]
    a, b = np.sort(np.where(delay > 0, delay, 999), axis=1)[:, :2].T
    assert (b[reply > 0] - a[reply > 0] <= 128).all()
    rows = []
    for split in ("teams", "maps", "extra"):
        with np.load(OUT / f"gapreplymix-{split}-local.npz") as z:
            r = z["r"]
            for key in ("full", "base", "wrong", "masked"):
                p = z[key][:, 1:].reshape(-1, 2, 5).sum(1)
                for task, values in dict(follow=[1, 2, 3, 4], same_side=[1, 2], answer=[3, 4], trade=[3]).items():
                    score = p[:, values].sum(1)
                    y = np.isin(reply[r], values)
                    possible = np.unique(rd[r[y]]).size
                    for cut in (0.1, 0.25, 0.4):
                        pick = choose(rd[r], t[r], score >= cut)
                        if not len(pick):
                            continue
                        hit = pick[y[pick]]
                        lead = a[r[hit]] / 64
                        other = b[r[hit]] / 64
                        pred = score[pick]
                        ok = y[pick]
                        ece = abs(np.bincount(np.minimum(9, (10 * pred).astype(int)), pred - ok)).sum() / len(pick)
                        rows.append(
                            dict(
                                split=split,
                                model=key,
                                task=task,
                                threshold=cut,
                                rounds=np.unique(rd[r]).size,
                                possible=possible,
                                calls=len(pick),
                                hits=len(hit),
                                false_alarms=len(pick) - len(hit),
                                forecast=pred.mean(),
                                precision=ok.mean(),
                                ece=ece,
                                recall=len(hit) / possible,
                                timely_first=(lead >= 1).sum(),
                                timely_second=(other >= 1).sum(),
                                median_first=np.median(lead) if len(hit) else None,
                                median_second=np.median(other) if len(hit) else None,
                            )
                        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapreplycal.csv", index=False)
    print(table.query("task=='follow' and (model=='full' or threshold==.25)").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
