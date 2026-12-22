"""Clinozoisite. Does knowing who shoots change later survival forecasts?

Compare the conditional branch to Ready on identical development
clocks. Neither fit receives the real shooter at inference. Assess
whether the first gun killer dies within the horizon on all pauses.
Intervals resample series, treating predictions as fixed.
"""

import pandas as pd
from clinozoisitebranch16 import path as linked
from clinozoisitescore16 import (
    OUT,
    SPLITS,
    bootstrap,
    costs,
    development,
    load,
    path,
    predict,
    prices_by_age,
    read,
    transfer,
    truth,
)


def main():
    z = transfer(load())
    y = truth(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        rates = prices_by_age(z, s)
        old, new = [costs(z, y, predict(z, read(z, file), rates)) for file in (path(s, "ready"), linked(s, "branch"))]
        for age in (0, 16, 32):
            m = z["age"] == age
            stat = bootstrap(d, z["r"][m])
            for name, v in new.items():
                if name == "rank":
                    continue
                a, b = v[m], old[name][m]
                rows.append(dict(split=s, age=age, task=name, n=len(a), score=a.mean(), base=b.mean(), **stat(b - a)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "clinozoisitecheck.csv", index=False, float_format="%.10f")
    print(df.query("age==0 and task=='loss'").to_string(index=False))


if __name__ == "__main__":
    main()
