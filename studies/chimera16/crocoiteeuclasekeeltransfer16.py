"""Compare direct, normalized and staged estimates and integrate the next-casualty law."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclasekeel" + k + "-local.npz")


def normalize(p, mass):
    return np.c_[mass[:, None] * p / p.sum(1, keepdims=True), 1 - mass]


def predictions(k, q):
    row, v = q["row"], q["v"]
    for tag in ["base", "view", "wrong", "lag", "cue", "fake"]:

        def restore(t, tag=tag):
            p = np.zeros_like(q["target"], float)
            p[row, v] = q[k + tag + t]
            return p

        mass = q[k + tag + "first"]
        yield tag, normalize(restore("which"), mass)
        if tag == "view":
            yield "same", normalize(restore("risk"), mass)
            yield "direct", normalize(restore("risk"), restore("risk").sum(1).clip(0, 1))
            yield "long", normalize(restore("dead"), mass)


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    a = read("access", store)
    q = read("risk", store)
    clock = read("clock", store)
    value = read("price", store)
    y = clock["y"]
    live = a["live"]
    no = ~q["target"].any(1)
    truth = np.c_[q["target"], no].astype(float)
    ct = truth[:, 5:10].sum(1)
    many = live[:, 5:].sum(1) > 1
    for k, _, _ in folds(b, src):
        err = {}
        for tag, prob in predictions(k, q):
            assert not prob[:, :10][~live].any()
            np.testing.assert_allclose(prob.sum(1), 1)

            def score(name, prob=prob, k=k):
                return ((value[k + name] * prob).sum(1) - y) ** 2

            err[tag] = np.c_[
                ((prob - truth) ** 2).sum(1),
                (prob[:, -1] - no) ** 2,
                (prob[:, 5:10].sum(1) - ct) ** 2,
                score("routeside"),
                score("routekit"),
                score("routefull"),
                score("holderfull"),
            ]
        tests = [("view", t) for t in err if t != "view"]
        win = {name: err["view"][:, j : j + 1] for j, name in enumerate(["side", "kit", "full", "holderfull"], 3)}
        for tag in ["route", "holder"]:
            win[tag] = ((clock[k + tag + "8"] - y) ** 2)[:, None]
        for scope, mask in dict(all=y >= 0, many=many, late=a["age"] >= 26 * 64, no_attempt=~a["prior"]).items():
            mask = mask & ~q["multiple"]
            compare(
                rows,
                d,
                a["r"],
                mask,
                0,
                scope,
                k[:-1],
                err,
                tests,
                ["joint", "none", "ct", "side", "kit", "full", "holderfull"],
            )
            compare(
                rows,
                d,
                a["r"],
                mask,
                0,
                scope,
                k[:-1],
                win,
                [("full", t) for t in win if t != "full"]
                + [("holderfull", "holder"), ("side", "route"), ("kit", "route")],
                ["win"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekeeltransfer.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
