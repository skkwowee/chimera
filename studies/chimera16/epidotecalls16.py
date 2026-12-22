"""Epidote. One pre-outcome call per side, round and question. Development only."""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dolomitescore16 import tasks
from epidotereach16 import load as rival
from epidotescore16 import OUT, index, load, read, truth


def lists():
    for isr, z in enumerate((load(), rival())):
        i = index(z)
        model, ref = ("reach", "fan") if isr else ("conditional", "motion")
        p = tasks(read(z, "strict", model))
        q = tasks(read(z, "strict", ref))
        y = truth(z)
        for k, cut in (
            [("answer", 0.1), ("repeat", 0.1)] if isr else [("kill", 0.25), ("safe", 0.20), ("unanswered", 0.20)]
        ):
            name = p[k].argmax(1)
            prob = p[k].max(1)
            ix = first(z["r"][i] * 2 + z["side"][i], z["tick"][i], prob, prob >= cut)
            good = y[k][ix, name[ix]] > 0
            yield z, i, k, cut, p[k], q[k], name, ix, good


def main():
    rows = []
    for z, i, k, c, p, _, names, ix, good in lists():
        j = i[ix[good]]
        lead = np.minimum(z["lead"][j], z["delay"][j]) / 64
        rows.append(
            dict(
                task=k,
                cut=c,
                eligible=len(np.unique(z["r"][i] * 2 + z["side"][i])),
                calls=len(ix),
                hits=good.sum(),
                miss=(~good).sum(),
                observed=good.mean(),
                pred=p[ix, names[ix]].mean(),
                lead=np.median(lead),
                half=(lead >= 0.5).sum(),
                second=(lead >= 1).sum(),
            )
        )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "epidotecalls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
