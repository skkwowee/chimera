"""Train small conditional models on ordered exchanges inside the fold.
Apply to *every* held candidate with a common exchange probability.
Do not condition the operational forecast on future contact."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, score, units
from crocoitecontestvalue16 import m
from crocoiteonairpair16 import events
from crocoitepreaimaudit16 import FILE as AUDIT
from crocoitepreaimphys16 import FILE as PHYS
from crocoitepreaimphys16 import at, development, g, motion, sample
from crocoitepreaimstage16 import FILE


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(PHYS) as f, np.load(AUDIT) as b:
        s, w, p, v, vacant, give, take, project = [
            f[k] for k in ("s", "w", "p", "v", "vacant", "give", "take", "project")
        ]
        now, proj, _, _ = motion(z, s, w, p, b["move"])
        np.testing.assert_array_equal(now, f["now"])
        np.testing.assert_array_equal(proj("full"), f["aim"])
    ordered = give != take
    truth = (give < take).astype(float)
    ids, r = np.unique(z["r"][s], return_inverse=True)
    named = dict(all=s >= 0, original=w == v, relief=vacant & (w != v), project=project)
    plan = units(dict(r=ids), r, named)
    diagnostic = units(dict(r=ids), r, {k: a & ordered for k, a in named.items()})
    x = at(z, 32)[s]
    idx = np.arange(len(s))
    count = events(z)

    def player(k):
        clock = (100 * z["r"][s].astype(np.int64) + k) * 10**7 + z["t"][s]
        return np.c_[
            x[idx, k, 5:8],
            x[idx, k, 8].clip(0, 30),
            x[idx, k, 9:12],
            x[idx, k, 14] > 0,
            count("shot", 16, 32, clock),
            count("take", 16, 32, clock),
        ]

    state = np.c_[
        w == v,
        w < 5,
        w == z["i"][s],
        p == z["i"][s],
        player(w),
        player(p),
        np.linalg.norm(x[idx, w, :3] - x[idx, p, :3], axis=1),
    ]
    mats = dict(
        state=state,
        current=np.c_[state, now],
        projected=np.c_[state, proj("full")],
        reverse=np.c_[state, proj("reverse")],
        turn=np.c_[state, proj("turn")],
        both=np.c_[state, now, proj("full")],
    )
    with np.load(FILE) as f:
        for k, a in dict(s=s, w=w, p=p).items():
            np.testing.assert_array_equal(f[k], a)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            prob = f[split + "_full"]
            winner = dict(neural=prob[:, 1], flat=np.full(len(s), 0.5))
            for mode, mat in mats.items():
                values = np.zeros(len(s))
                for train, test in zip(tr[:, s], te[:, s], strict=True):
                    train = train & ordered
                    xx, st = m.transform(mat, train)
                    values[test] = m.expit(st(mat[test]) @ m.logistic(xx, truth[train], penalty=100))
                winner[mode] = values
            score(
                rows,
                d,
                diagnostic,
                split,
                "conditional",
                {k: ((a - truth) ** 2)[:, None] for k, a in winner.items()},
                ["winner"],
                "current",
            )
            pred = {k: a * prob[:, 0] for k, a in winner.items()}
            pred.update(direct=prob[:, 11], race=prob[:, 3:7].sum(1))
            score(
                rows,
                d,
                plan,
                split,
                "forecast",
                {k: ((a - truth) ** 2)[:, None] for k, a in pred.items()},
                ["first"],
                "current",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepreaimwinner.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
