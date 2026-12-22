"""Hausmannite. Performance as the post-kill response unfolds.

Primary comparison is named trader Brier at the 16-tick update
against Frozen. These are conditional evaluations on still-live
races. Restrict both forecasts to the same population and the same
deadline, without conditioning on whether a trade occurs. A mask
in every model excludes players dead by that look. Also measure
trader survival, double kills, first gun exchange and direction.
Compare the network against a direct outcome head, support controls,
and naive reuse of the initial distribution with impossible traders
returned to the no-trade category. Development only.
"""

import numpy as np
import pandas as pd
from hausmannitebank16 import STEP
from hausmannitegate16 import FILE, development, outcomes, read
from smithsonitescore16 import OUT, assess, gather


def decode(q):
    part = q[:, :22].reshape(-1, 2, 11)
    o = part.sum(1)
    name = o[:, :10].reshape(-1, 5, 2)
    town = part[:, :, :10].reshape(-1, 2, 5, 2).sum(2)
    v = dict(
        joint=q[:, :22],
        actor=np.c_[name.sum(2), o[:, 10]],
        traded=1 - o[:, 10],
        safe=town[:, :, 0].sum(1),
        reply=o,
        survive=np.c_[name[:, :, 0], 1 - town[:, :, 0].sum(1)],
        loss=town[:, :, 1].sum(1),
        double=part.sum(2)[:, 1],
        six=np.concatenate([town, part[:, :, 10:]], 2).reshape(-1, 6),
    )
    if q.shape[1] > 22:
        v.update(exchange=q[:, 22:], rival=np.c_[q[:, 22:32].reshape(-1, 5, 2).sum(2), q[:, 32]])
    return v


def reset(z, q):
    u = q[z["anchor"], :22].reshape(-1, 2, 11).copy()
    total = u.sum(2)
    u[:, :, :10] *= np.repeat(z["live"], 2, axis=1)[:, None, :]
    u[:, :, 10] = total - u[:, :, :10].sum(2)
    return u.reshape(-1, 22)


def assess_one(rows, z, frame, s, m, tag, k, y, p, key):
    assess(rows, dict(r=z["r"][m]), frame.iloc[m], s, tag + "_" + k, y[m], {a: b[m] for a, b in p.items()}, [key])


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    actual = decode(np.c_[np.eye(22)[outcomes(z)], np.eye(11)[z["first"]]])
    np.testing.assert_array_equal(actual["actor"].argmax(1), z["trader"])
    np.testing.assert_array_equal(actual["survive"].argmax(1), z["safe"])
    rows = []
    for s in ("strict", "teams", "maps"):
        p = gather(FILE, z, s)
        p["reuse"] = reset(z, p["stage"])
        pred = {k: decode(q) for k, q in p.items()}
        for t in STEP:
            here = z["dt"] == t
            tag = "tick" + str(t)
            for k, y in actual.items():
                if s != "strict" and k not in ("actor", "joint", "safe", "rival"):
                    continue
                v = {a: b[k] for a, b in pred.items() if k in b}
                if not t:
                    v.pop("reuse", None)
                assess_one(rows, z, frame, s, here, tag, k, y, v, "stage")
            if t == 16:
                for name, m in (
                    ("still", z["blocked"] & z["blocked"][z["anchor"]]),
                    ("new", ~z["blocked"] & z["blocked"][z["anchor"]]),
                    ("open", ~z["blocked"][z["anchor"]]),
                    ("many", z["live"].sum(1) > 1),
                ):
                    for task in ("actor", "traded"):
                        v = {
                            a: b[task]
                            for a, b in pred.items()
                            if a in ["stage", "direct", "frozen", "multi", "reuse", "muted"]
                        }
                        assess_one(rows, z, frame, s, here & m, name, task, actual[task], v, "stage")
            print(
                s,
                t,
                here.sum(),
                {
                    k: round(float(((h["actor"][here] - actual["actor"][here]) ** 2).sum() / here.sum()), 6)
                    for k, h in pred.items()
                },
            )
    pd.DataFrame(rows).to_csv(OUT / "hausmannitescore.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
