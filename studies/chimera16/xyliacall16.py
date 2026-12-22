"""Xylia. Same-clock camera comparisons on the strict panel only.

Earliest qualifying injury in the round under either forecast. Compare
both models' best nomination at that clock even when one is below the
cut. One nomination per round, forecast tie break then slot. Positive
gain means higher accuracy. A lead of one second is required by the
event definition. Conditional on the nominations, not a live policy.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from willowfinscore16 import bootstrap, first, late, outside
from xyliaresponse16 import LABEL
from xyliaresponse16 import read as react
from xyliascore16 import BANK, FILE, read


def main():
    with np.load(FILE) as f:
        t = dict(f)
    with np.load(BANK) as f:
        b = dict(f)
    with np.load(LABEL) as f:
        v = dict(f)
    d = development()[0]
    rows = []
    m = outside(t)
    q = read(t, "strict", "both")
    ix = np.arange(len(m))

    def call(p, task):
        if task == "line":
            z = p["delayed"]
            y = v["opp"]
            lag = v["dt"]
        else:
            z = late(p["gun"])[..., :10]
            y = b["role"]
            lag = b["lag"]
        a = m * (z.sum(2) if task == "entry" else z.max(2))
        who = a.argmax(1)
        k = ix, who
        name = z[k].argmax(1)
        hit = (lag[k] >= 64) & (lag[k] <= 192) & (y[k] < z.shape[2])
        if task != "entry":
            hit &= name == y[k]
        return a[k], who, hit, lag[k]

    for task, cut in [("entry", 0.45), ("named", 0.20), ("line", 0.25)]:
        line = task == "line"
        p, a, ok, dt = call(react(t, "strict", "joint") if line else q, task)
        for key in ("solo", "flat", "nosound") if line else ("original", "solo", "direct"):
            base = react(t, "strict", key) if line else read(t, "strict", key)
            v0, b0, hit, lag = call(base, task)
            peak = np.maximum(p, v0)
            keep = ix[peak >= cut]
            j = keep[first(t["r"][keep], t["clock"][keep], peak[keep])]
            delta = ok[j].astype(float) - hit[j]
            rows.append(
                dict(
                    task=task,
                    ref=key,
                    n=len(j),
                    different_actor=(a[j] != b0[j]).sum(),
                    hits=ok[j].sum(),
                    base_hits=hit[j].sum(),
                    rate=ok[j].mean(),
                    base_rate=hit[j].mean(),
                    forecast=p[j].mean(),
                    base_forecast=v0[j].mean(),
                    median=np.median(dt[j][ok[j]]) / 64,
                    ref_median=np.median(lag[j][hit[j]]) / 64,
                    **bootstrap(d, t["r"][j])(delta),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "xyliacall.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
