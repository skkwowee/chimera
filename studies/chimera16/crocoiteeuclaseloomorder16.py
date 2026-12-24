"""Two losses within a single two-second window and the linked subset."""

import numpy as np
import pandas as pd
from crocoiteeuclasecanthistory16 import store as cant
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclaseflintpose16 import store as flint
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewanelaw16 import S


def store(k):
    return OUT / ("crocoiteeuclaseloom" + k + "-local.npz")


def predictions(k, z, q, old):
    both = S.min(1) > 0

    def vals(name):
        a = k + name
        return [z[a + t] for t in ["any", "early", "double", "link", "cond", "timed", "share"]]

    fast = vals("one")[0]
    for tag in ["one", "eight", "base", "swap", "reverse"]:
        first, early, double, link, cond, timed, share = vals(tag)
        yield tag, double, link
        if tag in ("one", "eight"):
            law = (q[k + "one"] if tag == "one" else old[k + "both"])[:, both].sum(1)
            yield "law" + tag, law, law * share
            yield "chain" + tag, first * cond, first * cond * share
            yield "fast" + tag, fast * cond, fast * cond * share
            joint = fast * ((1 - early) * timed[:, 0] + early * timed[:, 1])
            yield "time" + tag, joint, joint * share


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    z = read("branch", store)
    p = read("label", store)
    q = read("team", cant)
    old = read("team", flint)
    for k, _, _ in folds(b, src):
        err = {}
        for tag, double, link in predictions(k, z, q, old):
            err[tag] = np.c_[(double - p["both"]) ** 2, (link - p["linked"]) ** 2]
        tests = (
            [("one", tag) for tag in ("base", "swap", "reverse", "eight")]
            + [
                ("fasteight", tag)
                for tag in ("chainone", "chaineight", "timeeight", "one", "eight", "laweight", "lawone")
            ]
            + [("timeone", "timeeight"), ("timeeight", "eight"), ("laweight", "eight")]
        )
        for scope, mask in dict(all=r >= 0, multi=count.min(1) > 1, equal=count[:, 0] == count[:, 1]).items():
            compare(rows, d, r, mask, 0, scope, k[:-1], err, tests, ["both", "linked"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseloomorder.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
