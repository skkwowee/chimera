"""Feldspar. Earliest eligible alert in each round, side and list."""

import numpy as np
import pandas as pd
from camelliaview16 import first
from feldsparscore16 import OUT, combine, links, load, read, tasks, truth
from feldsparwarning16 import recode, restrict, timer


def lists():
    z = load()
    i = np.arange(len(z["r"]))
    a = read(z, "strict", "chronology")
    for mode in range(3):
        if mode == 0:
            p = tasks(a)
            q = tasks(read(z, "strict", "motion"))
            y = truth(z)
            rules = [("dealer", 0.2), ("safe", 0.15), ("lost", 0.15)]
        elif mode == 1:
            p = tasks(timer(z, "strict", "timer", 1))
            q = tasks(timer(z, "strict", "direct", 1))
            y = tasks(restrict(np.eye(183)[recode(z)], 1))
            rules = [("actor", 0.12)]
        else:
            p = links(combine(a, read(z, "strict", "chain", True)))
            q = links(read(z, "strict", "direct", True))
            y = truth(z, True)
            rules = [("helper", 0.05), ("survive", 0.025)]
        for k, cut in rules:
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
    df.to_csv(OUT / "feldsparcalls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
