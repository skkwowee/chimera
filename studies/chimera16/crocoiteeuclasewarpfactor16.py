"""Score mean seed-specific errors, not an ensemble, with paired series resamples."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read
from crocoiteeuclasewarpsample16 import keel


def store(k):
    return OUT / ("crocoiteeuclasewarp" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    rows = []

    at = read("access", keel)
    q = read("sample", store)
    y = b["win"][src[at["i"]]]
    r = at["r"]
    groups = dict(
        all=y >= 0,
        early=at["age"] < 16 * 64,
        late=at["age"] >= 26 * 64,
        equal=at["live"][:, :5].sum(1) == at["live"][:, 5:].sum(1),
        no_attempt=~at["prior"],
    )
    tests = [("all", tag) for tag in ("kill", "same", "thin", "one", "four", "before", "first", "last")] + [
        ("same", "thin"),
        ("same", "kill"),
        ("thin", "kill"),
        ("before", "kill"),
        ("before", "thin"),
        ("four", "one"),
    ]
    for k, _, _ in folds(b, src):
        err = {name: ((q[k + name] - y) ** 2)[:, None] for name in ["all", "same", "kill", "before", "first", "last"]}
        for tag in ["thin", "one", "four"]:
            losses = np.column_stack([(q[k + tag + str(seed)] - y) ** 2 for seed in range(12)])
            err[tag] = losses.mean(1, keepdims=True)
            for seed in range(12):
                err[tag + str(seed)] = losses[:, seed : seed + 1]
        for scope, mask in groups.items():
            extra = (
                [("all", tag + str(seed)) for tag in ["thin", "one", "four"] for seed in range(12)]
                if scope == "all"
                else []
            )
            compare(rows, d, r, mask, 0, scope, k[:-1], err, tests + extra, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasewarpfactor.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
