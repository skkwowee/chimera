"""Check transfer against matched penalties, and shrink its conditional adjustment."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasesergefit16 import data, folds, read, spool, store, voile
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    z = read("carry", store)
    rows = []
    for k, _, _ in folds(b, o["src"][ix]):
        preds = {name[len(k) :]: p for name, p in z.items() if name.startswith(k)}
        tests = []
        for pen in ["1", "3", "10"]:
            ref = "direct" + pen
            target = "joint" + pen + "split"
            blend = "half" + pen
            preds[blend] = 0.5 * (preds[ref] + preds[target])
            tests.extend(
                [
                    (target, "localdirect"),
                    (ref, "localdirect"),
                    (target, "localjointsplit"),
                    (blend, ref),
                    (blend, "localdirect"),
                ]
            )
        vals = {name: ((p - z["y"]) ** 2)[:, None] for name, p in preds.items()}
        for scope, mask in [("all", ix >= 0), ("first", o["age"][ix] < 640), ("later", o["age"][ix] >= 640)]:
            compare(rows, d, o["r"][ix], o["core"][ix] & mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesergeblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
