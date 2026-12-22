"""Crocidolite. Identify the finisher and predict the cost of the kill.

At every quarter-second reading score all ten player forecasts.
Route adds whether the killer is also the first source, with
fractional credit for ties. Switch means a different finisher.
Fallen means the finisher dies by any cause on the kill tick or
within the following 96 ticks. No minimum observation length.
Labels sum across players and two simultaneous events can both
contribute. Compare the new killer attribution with assuming
the first source will finish. Tempo has no finisher survival or
switch head. Development only, fixed forecasts, series bootstrap.
"""

import numpy as np
import pandas as pd
from crocidolitefinish16 import FILE, MAIN, OUT, TEST, development, pack, read, targets
from lepidocrocitescore16 import TEMPO, assess_one, person, selected


def reduce(q):
    wound = q[:, :, :10].reshape(-1, 10, 5, 2)
    lethal = q[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3, keepdims=True)
    return np.concatenate([np.concatenate([wound, lethal], 3).reshape(-1, 10, 15), q[:, :, 20:21]], 2)


def terms(q):
    cost = q[:, :, 10:20].reshape(-1, 10, 5, 2)
    p = common(reduce(q))
    p.update(
        full=q[:, :, :21],
        fallen=cost[:, :, :, 1].sum(2),
        safe=cost[:, :, :, 0].sum(2),
        safe_pair=cost[:, :, :, 0],
        fall_pair=cost[:, :, :, 1],
    )
    if q.shape[2] == 31:
        same = q[:, :, 10:20] - q[:, :, 21:]
        assert same.min() >= -1e-7
        p.update(
            route=np.concatenate([q[:, :, :10], same, q[:, :, 20:]], 2),
            switch=q[:, :, 21:].sum(2),
            repeat=same.sum(2),
            switch_pair=q[:, :, 21:].reshape(-1, 10, 5, 2).sum(3),
        )
    return p


def common(q):
    v = person(q)
    a = q[:, :, :15].reshape(-1, 10, 5, 3)[:, :, :, 2]
    return dict(
        result=q,
        injury=v["injury"],
        death=v["lost"],
        killer=a,
        finish=np.concatenate([a, 1 - a.sum(2, keepdims=True)], 2),
    )


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    actual = terms(pack(targets(z)[0][m]))
    rows = []
    print("deaths, fall, change", *[actual[k].sum() for k in ("death", "fallen", "switch")])
    for s in ("strict", "teams", "maps"):
        raw = selected(FILE, z, s, m, MAIN + TEST)
        models = {k: terms(v) for k, v in raw.items()}
        models["tempo"] = common(selected(TEMPO, z, s, m, ["tempo"])["tempo"])
        for task, b in actual.items():
            cmp = {k: p[task] for k, p in models.items() if task in p}
            assess_one(rows, here, fr, s, np.ones(len(b), bool), "all", task, b, cmp, "stage")
        print(
            s,
            {k: round(float(((p["finish"] - actual["finish"]) ** 2).sum((1, 2)).mean()), 7) for k, p in models.items()},
        )
    pd.DataFrame(rows).to_csv(OUT / "crocidolitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
