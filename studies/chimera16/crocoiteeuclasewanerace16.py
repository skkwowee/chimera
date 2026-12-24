"""Does interaction with defuse slack improve survival transfer, or only the direct model?"""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasewanelaw16 import OUT, data, folds, read, relay, spur, store


def scopes(count, n):
    return dict(
        all=count[:, 0] > 0,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        lone=count.min(1) == 1,
        late=n["age"] >= 25 * 64,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    finish = read("finish", store)
    risk = read("risk", store)
    law = read("law", store)
    price = read("price", store)
    direct = read("direct", spur)
    ctrl = read("control", relay)
    e = read("exchange", relay)
    y = b["win"][src]
    attempt = a["tap"] < 9999
    for k, _, _ in folds(b, src):
        base = direct[k + "winroute"]
        prior = base + ((e[k + "cue"][:, 1:] - e[k + "access"][:, 1:]) * ctrl[k + "price"]).sum(1)
        x = law[k + "cue128"] - law[k + "access128"]
        z = risk[k + "historylaw"] - risk[k + "movelaw"]
        v = price[k + "slack128"]
        mv = price[k + "multi128"]
        p = dict(base=base, prior=prior, rich=direct[k + "winrich"])

        def delta(weights, v=v):
            return (weights * v).sum(1)

        p.update(
            count=base + delta(x),
            slot=base + delta(z),
            twice=base + 2 * delta(x),
            double=base + 2 * delta(z),
            combined=base + delta(x + z),
            flat=base + delta(x + z, mv),
            nohistory=base + delta(x + risk[k + "woundlaw"] - risk[k + "movelaw"]),
            fake=base + delta(x + risk[k + "fakelaw"] - risk[k + "movelaw"]),
            nochange=base + delta(x + risk[k + "laglaw"] - risk[k + "movelaw"]),
        )
        tests = [
            ("combined", tag)
            for tag in [
                "base",
                "prior",
                "rich",
                "twice",
                "double",
                "count",
                "slot",
                "flat",
                "nohistory",
                "fake",
                "nochange",
            ]
        ]
        err = {}
        for tag in ["direct", "current", "still", "toward", "pace", "wrong", "rich"]:
            win, start, finishprob, chain = finish[k + tag].T
            value = finish[k + tag + "price"]
            err[tag] = np.c_[(win - y) ** 2, (start - attempt) ** 2, (chain - y) ** 2]
            p[tag + "win"] = win
            p[tag + "chain"] = chain
            p[tag + "mix"] = (law[k + "cue128"] * value).sum(1)
            p[tag + "both"] = win + delta(x + z, value)
            p[tag + "reprice"] = base + delta(x + z, value)
            tests.extend(
                [
                    (tag + "chain", tag + "win"),
                    (tag + "mix", "prior"),
                    (tag + "both", "combined"),
                    (tag + "reprice", "combined"),
                ]
            )
        vals = {tag: ((prob.clip(0, 1) - y) ** 2)[:, None] for tag, prob in p.items()}
        for scope, mask in scopes(count, n).items():
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["win"])
            compare(
                rows,
                d,
                r,
                mask,
                0,
                scope,
                k[:-1],
                err,
                [("toward", tag) for tag in err if tag != "toward"],
                ["direct", "start", "chain"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewanerace.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
