"""Score all eligible helpers, then rank within each side given a hit."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import OUT, SPLITS, compare, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("land")) as n, np.load(store("ally")) as a, np.load(store("assist")) as net:
        i = a["i"]
        y = a["y"]
        group = 2 * i + a["defensive"]
        size = len(n["i"]) * 2
        r = n["r"][i]
        tests = [
            ("range", "base"),
            ("rotate", "range"),
            ("motion", "range"),
            ("sight", "motion"),
            ("swap", "sight"),
            ("old", "sight"),
            ("cue", "sight"),
            ("fake", "cue"),
            ("turn", "sight"),
        ]

        def total(v):
            return np.bincount(group, weights=v, minlength=size)

        for split in SPLITS:
            k = split + "_"
            pred = {key[len(k) :]: net[key] for key in net if key.startswith(k)}
            loss = {key: (p - y) ** 2 for key, p in pred.items()}
            for name, mask in dict(
                all=i >= 0,
                multi=a["count"] > 1,
                wounded=a["defensive"],
                shooter=~a["defensive"],
                first=n["first"][i] & (n["lag"][i] == 0),
            ).items():
                compare(rows, d, r, mask, -1, name, split, loss, tests, ["before", "after", "any"])
            for target, label in enumerate(("before", "after", "any")):
                mask = (total(y[:, target]) > 0) & (total(np.ones(len(i))) > 1)
                scores = {}
                for name, p in pred.items():
                    v = p[:, target]
                    peak = np.full(size, -np.inf)
                    np.maximum.at(peak, group, v)
                    best = v == peak[group]
                    scores[name] = (1 - total(y[:, target] * best) / total(best).clip(1))[:, None]
                scores["random"] = (1 - total(y[:, target]) / total(np.ones(len(i))).clip(1))[:, None]
                compare(
                    rows,
                    d,
                    np.repeat(n["r"], 2),
                    mask,
                    -1,
                    "rank" + label,
                    split,
                    scores,
                    [*tests, ("sight", "random"), ("sight", "range")],
                    ["miss"],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequiverrank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
