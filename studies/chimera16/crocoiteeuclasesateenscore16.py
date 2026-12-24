"""Compare direct changes to the race and the conditional direction-only versions."""

import pandas as pd
from crocoiteeuclasesateenjudge16 import OUT, compare, data, folds, losses, pairs, read, store, weave
from crocoiteeuclasesateenprice16 import alternatives, load


def main():
    b, d, src, n, f = data()
    z = read("duel", store)
    stage = load()
    a = read("data", weave)
    e, rev, yes, y = pairs(a)
    i = a["i"]
    pair = (a["actor"][i] == a["u"]) & (a["victim"][i] == a["v"])
    rows = []
    tests = [
        ("focus", "motion"),
        ("focus", "aim"),
        ("cue", "motion"),
        ("cue", "swap"),
        ("cue", "fresh"),
        ("swap", "motion"),
        ("support", "motion"),
    ]
    for k, _, _ in folds(b, src):
        options = {"early": {}, "late": {}, "any": {}}
        for window, tag, q in alternatives(stage, z, e, rev, k):
            options[window][tag] = q
            options["any"][tag] = options["any"].get(tag, 0) + q
        for window, pred in options.items():
            target = pair if window == "any" else pair & ((a["dt"][i] <= 32) == (window == "early"))
            vals = {name: losses(q, e, rev, i, target)[: len(src)] for name, q in pred.items()}
            for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
                compare(
                    rows, d, n["r"], mask, 0, window + scope, k[:-1], vals, tests, ["time", "side", "pair", "order"]
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
