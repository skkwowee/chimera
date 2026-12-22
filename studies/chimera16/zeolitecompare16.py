"""Zeolite. Compare reversing order and coupling to a logical repair.

Repair uses Parallel marginals, assigning no shots to cases without
early damage, up to capacity. Feasible applies this to each candidate.
"""

import pandas as pd
from zeoliterace16 import MAIN, TEST, path
from zeolitescore16 import OUT, SPLITS, compare, development, errors, load, read, summaries, targets, truth


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        for key in ("squad", "parallel", "count"):
            i, data = read(z, s, key)
            if not pool:
                y = summaries(truth(z, t, i))
            pool[key] = errors(data, y)
        for key in MAIN + (TEST if s == "strict" else ()):
            i, data = read(z, s, key, path)
            pool[key] = errors(data, y)
        cases = [(a, b) for a in MAIN for b in ("squad", "parallel", "count")]
        cases.append(("joint", "reverse"))
        if s == "strict":
            cases.extend([("joint", "no_prior"), ("joint", "flat"), ("squad", "flat")])
        compare(rows, z, i, d, s, pool, cases)
        for key in ("squad", "count", "joint", "reverse"):
            reduced = {key: dict(quiet=pool[key]["quiet"]), "repair": dict(quiet=pool["parallel"]["feasible"])}
            compare(rows, z, i, d, s, reduced, [(key, "repair")])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "zeolitecompare.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='quiet' and ref=='repair'").to_string(index=False))


if __name__ == "__main__":
    main()
