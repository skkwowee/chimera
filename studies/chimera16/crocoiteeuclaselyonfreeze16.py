"""Retrospective attribution with the actual killer and victim supplied by the spectator."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonnet16 import data, folds, path, read, weave
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    z = read("race", path)
    z.update(read("corner", path))
    z.update(read("isolate", path))
    edge = z["edge"]
    i = a["i"][edge]
    r = a["r"][i]
    valid = (a["actor"][i] == a["u"][edge]) & (a["victim"][i] == a["v"][edge]) & (i < len(src))
    valid &= np.bincount(edge)[edge] > 1
    rows = []
    for mode in ["first", "last"]:
        idx = np.flatnonzero(valid)
        key = r.astype(np.int64) * 10**7 + a["tick"][i] + a["dt"][i]
        sign = 1 if mode == "first" else -1
        order = idx[np.argsort(sign * a["tick"][i[idx]].astype(np.int64))]
        chosen = edge[order[np.unique(key[order], return_index=True)[1]]]
        keep = np.isin(edge, chosen)
        j = a["u"][z["idx"][keep]]
        _, start, group = np.unique(edge[keep], return_index=True, return_inverse=True)
        h = i[keep][start]
        rid = a["r"][h]
        actual = a["responder"][h]
        ok = actual >= 0
        print(mode, len(h), sum(ok), np.median(a["dt"][h][ok]))
        rowsel = np.arange(len(h))
        for k, _, _ in folds(b, src):
            vals = {}
            for tag in ["view", "average", "rotateboth", "openonly", "inverted"]:
                x = np.zeros((len(h), 10))
                x[group, j] = z[k + tag][keep]
                x /= x.sum(1, keepdims=True)
                correct = x.argmax(1) == actual
                loss = ((x - (np.arange(10) == actual[:, None])) ** 2).sum(1)
                vals[tag] = np.c_[loss, ~correct]
                if k == "strict_":
                    print(tag, sum(correct), x.max(1)[ok].mean())
                    if tag == "average":
                        for q in [correct, ok & ~correct]:
                            t = rowsel[q][np.argmax(x[q].max(1))]
                            m = h[t]
                            print(
                                rid[t],
                                a["tick"][m],
                                a["actor"][m],
                                a["victim"][m],
                                a["dt"][m],
                                a["reply"][m],
                                x[t].argmax(),
                                actual[t],
                                x[t].max(),
                            )
            compare(
                rows,
                d,
                rid,
                ok,
                0,
                mode,
                k[:-1],
                vals,
                [("average", t) for t in ["view", "rotateboth", "openonly", "inverted"]],
                ["brier", "error"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselyonfreeze.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
