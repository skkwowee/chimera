"""Score terminal outcomes and updates at equal round weight."""

import numpy as np
import pandas as pd
from crocoiteeuclasechallisbase16 import data, folds, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT, spool
from crocoiteeuclasevoilefuture16 import store as voile


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    r = o["r"][ix]
    core = o["core"][ix]
    z = read("drift", store)
    ref = read("decomp", store)
    q = read("teacher", store)
    rows = []
    names = ["next", "one", "two", "four", "terminal"]
    for k, _, _ in folds(b, o["src"][ix]):
        preds = {key[len(k) :]: v for key, v in z.items() if key.startswith(k)}
        for tag in ["direct", "prior", "matchedhalf"]:
            preds[tag] = np.repeat(ref[k + tag][:, None], 5, axis=1)
        preds["outcome"] = np.repeat(preds["now"][:, 4:], 5, axis=1)
        preds["blend"] = np.broadcast_to(preds["now"][:, :4].mean(1, keepdims=True), preds["now"].shape)
        tests = [
            ("now", tag) for tag in ["direct", "bias", "state", "old", "swap", "pre", "outcome", "matchedhalf", "prior"]
        ]
        tests.extend([(tag, "now") for tag in ["nowrole", "nowhelp", "nowcue", "damage"]])
        tests.extend(
            [
                ("nowrole", "swaprole"),
                ("nowcue", "swapcue"),
                ("nowhelp", "swaphelp"),
                ("blend", "direct"),
                ("blend", "matchedhalf"),
            ]
        )
        for scope, target in [("win", z["y"][:, None]), ("update", np.c_[q[k + "future"], z["y"]])]:
            vals = {name: (p - target) ** 2 for name, p in preds.items()}
            compare(rows, d, r, core, 0, scope, k[:-1], vals, tests, names)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallistest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
