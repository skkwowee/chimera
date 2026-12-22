"""Epidote. Marginalize the unknown purchase before scoring each encounter.

Hold forecasts fixed for the series bootstrap. Include null explicitly in
the summed categorical Brier via the residual mass. Same clock, outcomes
and splits as Dolomite. Given is conditional on a unique actual kill.
Check that the stored blind fits have identical predictions under
all three hypothesized purchases. Dolomite uses its original seeds and
architecture widths without the new columns.
"""

import numpy as np
import pandas as pd
from dolomitescore16 import bootstrap, development, index, score, truth
from dolomitescore16 import read as previous
from epidotenet16 import MAIN, OUT, SPLITS, TEST, load, path
from epidotereply16 import MAIN as SECOND
from epidotereply16 import TEST as EXTRA
from epidotereply16 import path as reply


def raw(z, s, key):
    i = index(z)
    with np.load((reply if "use" in z else path)(s, key)) as f:
        for field in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[field][i], f[field])
        a = f["pred"]
    if key in ("blind", "feed"):
        for j in [1, 2]:
            np.testing.assert_allclose(a[:, 0], a[:, j], atol=2e-6)
    return a


def read(z, s, key):
    if key == "dolomite":
        return previous(z, s, "fan" if "use" in z else "chain")
    q = raw(z, s, key)[:, :, :90]
    buy = z["buy_" + s][index(z)]
    return np.einsum("ij,ijk->ik", buy.astype(float), q)


def evaluate(d, z, rows, task, main, test):
    i = index(z)
    r = z["r"][i]
    y = truth(z)
    stats = {}
    for name, valid in dict(
        all=np.ones(len(i), bool),
        given=y["any"] > 0,
        quiet=z["quiet"][i],
        movement=z["moving"][i],
        tied=z["counts"][i, 0] == z["counts"][i, 1],
    ).items():
        stats[name] = valid, bootstrap(d, r[valid])
    for s in SPLITS:
        model = main[0]
        current = score(read(z, s, model), y)
        for ref in main[1:] + ("dolomite",) + (test if s == "strict" else ()):
            if ref == "winner":
                continue
            other = score(read(z, s, ref), y)
            for scope, (m, stat) in stats.items():
                if scope not in ("all", "given") and (
                    s != "strict" or ref not in ("blind", "fan", "motion", "dolomite")
                ):
                    continue
                for k, b in current.items():
                    if (scope == "given") != (k == "given"):
                        continue
                    if scope not in ("all", "given") and k not in ("joint", "role", "safe", "answer", "repeat"):
                        continue
                    a = other[k]
                    rows.append(
                        dict(
                            split=s,
                            study=task,
                            scope=scope,
                            metric=k,
                            model=model,
                            ref=ref,
                            n=m.sum(),
                            base=a[m].mean(),
                            score=b[m].mean(),
                            **stat((a - b)[m]),
                        )
                    )


def main():
    rows = []
    d = development()[0]
    evaluate(d, load(), rows, "next", MAIN, TEST)
    evaluate(d, load(True), rows, "rival", SECOND, EXTRA)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "epidotescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and metric=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
