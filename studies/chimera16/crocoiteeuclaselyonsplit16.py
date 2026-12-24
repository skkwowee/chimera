"""Use different estimators for trade occurrence and responder identity, then integrate over all duels."""

import numpy as np
import pandas as pd
from crocoiteeuclaselyonlink16 import bank, data, folds, generate, read, weave
from crocoiteeuclaselyonnet16 import path
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    pack = bank()
    z = read("race", path)
    z.update(read("corner", path))
    z.update(read("isolate", path))
    edge = z["edge"]
    i = a["i"][edge]
    j = a["u"][z["idx"]]
    r = n["r"]
    who = a["responder"][: len(r)]
    hit = who[:, None] == np.arange(10)
    rows = []
    for k, _, _ in folds(b, src):
        _, q, p, _ = next(item for item in generate(a, k, pack) if item[0] == "oxford")

        def mass(x):
            return np.bincount(edge, x)[edge]

        view = z[k + "view"]
        cal = pack[1][k + "motion"]

        def combine(x, y):
            out = y * mass(x) / mass(y)
            np.testing.assert_allclose(mass(out), mass(x), atol=1e-7)
            return out

        choices = dict(view=view, calico=cal, average=z[k + "average"], splitcal=combine(cal, z[k + "average"]))
        for tag in ["average", "rotateboth", "openonly", "hideonly", "inverted", "switch", "free"]:
            choices["mix" + tag] = combine(view, z[k + tag])
        vals = {}
        for tag, x in choices.items():
            dist = np.bincount(10 * i + j, (q + p)[edge] * x, minlength=10 * len(a["r"])).reshape(-1, 10)[: len(r)]
            total = dist.sum(1)
            err = ((dist - hit) ** 2).sum(1)
            conditional = ((dist / np.maximum(total[:, None], 1e-15) - hit) ** 2).sum(1)
            vals[tag] = np.c_[err + (total - (who >= 0)) ** 2, err, conditional]
        tests = [("mixaverage", tag) for tag in choices if tag != "mixaverage"] + [("splitcal", "calico")]
        for scope, mask in [
            ("all", r >= 0),
            ("return", who >= 0),
            ("multi", f["live"].reshape(-1, 2, 5).sum(2).max(1) > 2),
        ]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["joint", "slots", "conditional"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaselyonsplit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
