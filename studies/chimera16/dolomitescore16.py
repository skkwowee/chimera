"""Dolomite. Score the full first kill and the encounter with the killer.

Sum Brier over mutually exclusive states with an implicit null. Each
eligible friendly team pause has equal weight. Positive gain favors
the named model. Evaluate the occurrence of a fight, its direction
and the joint friendly name, timing and fate. The given-direction
diagnostic selects actual unique events only after predicting.
Intervals resample series and hold all forecasts fixed.
"""

import numpy as np
import pandas as pd
from dolomiteanchor16 import load as rival
from dolomitenet16 import MAIN, OUT, SPLITS, TEST, load, path
from dolomitereply16 import MAIN as SECOND
from dolomitereply16 import TEST as EXTRA
from dolomitereply16 import path as reply
from history16 import development
from rotateroute16 import bootstrap


def index(z):
    return np.flatnonzero(z["use"]) if "use" in z else np.arange(len(z["r"]))


def read(z, s, key):
    i = index(z)
    with np.load((reply if "use" in z else path)(s, key)) as f:
        for field in ("r", "tick", "side"):
            np.testing.assert_array_equal(z[field][i], f[field])
        return f["pred"][:, :90].astype(float)


def tasks(p):
    q = p.reshape(-1, 5, 3, 2, 3)
    side = q.sum((1, 2, 4))
    return dict(
        joint=p,
        actor=q.sum((2, 3, 4)),
        role=q.sum((2, 4)),
        clock=q.sum((1, 3, 4)),
        direction=side,
        any=side.sum(1),
        given=side[:, 0] / side.sum(1).clip(1.0e-8),
        kill=q[:, :, :, 0].sum((2, 3)),
        fall=q[:, :, :, 1].sum((2, 3)),
        safe=q[:, :, :, 0, 0].sum(2),
        unanswered=q[:, :, :, 1, 0].sum(2),
        trade=q[:, :, :, 1, 1].sum(2),
        traded=q[:, :, :, 0, 1].sum(2),
        early=q[:, :, 0].sum((2, 3)),
        later=q[:, :, 1:].sum((2, 3, 4)),
        answer=q[:, :, :2, 0].sum((2, 3)),
        repeat=q[:, :, :2, 1].sum((2, 3)),
    )


def truth(z):
    return tasks(np.eye(91)[z["code"][index(z)], :90])


def score(p, y):
    out = {}
    for k, x in tasks(p).items():
        e = x - y[k]
        if e.ndim == 1:
            out[k] = e**2
        else:
            e = e.reshape(len(e), -1)
            out[k] = (e**2).sum(1) + e.sum(1) ** 2
    return out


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
        for ref in main[1:] + (test if s == "strict" else ()):
            if ref == "winner":
                continue
            other = score(read(z, s, ref), y)
            for scope, (m, stat) in stats.items():
                if scope not in ("all", "given") and (
                    s != "strict" or ref not in ("direct", "none", "motion", "ledger")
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
    evaluate(d, rival(), rows, "rival", SECOND, EXTRA)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "dolomitescore.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and metric=='joint'").to_string(index=False))


if __name__ == "__main__":
    main()
