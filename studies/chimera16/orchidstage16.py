"""Orchid. Evaluate the reciprocal contact forecast including quiet helpers.
Primary quiet full compares Coupled versus Parallel. All clocks retained
through eligibility, including deaths and rounds ending before firing.
Series bootstrap holds development predictions fixed.
"""

import pandas as pd
from orchidpair16 import MAIN, TEST, path
from orchidscore16 import OUT, SPLITS, compare, development, load, rate, read, targets


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, win = read(z, s, key, path)
            pool[key] = rate(z, t, i, q, win)
        for key in ("direct", "flow"):
            i, q, win = read(z, s, key)
            pool[key] = rate(z, t, i, q, win)
        tests = [("coupled", key) for key in keys[1:] + ("direct", "flow")] + [("parallel", "direct")]
        compare(d, z, t, i, s, pool, tests, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "orchidstage.csv", index=False, float_format="%.10f")
    print(table.query('scope=="quiet" and task=="full" and ref=="parallel"').to_string(index=False))


if __name__ == "__main__":
    main()
