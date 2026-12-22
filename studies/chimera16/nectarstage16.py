"""Nectar. Evaluate the competing risks forecast including quiet helpers.
Primary quiet late compares Risk versus Hazard. All clocks retained
through eligibility, including deaths and rounds ending before firing.
Series bootstrap holds development predictions fixed.
"""

import pandas as pd
from nectarrisk16 import MAIN, TEST, path
from nectarscore16 import OUT, SPLITS, compare, development, load, rate, read, targets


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
        for key in ("direct", "chain"):
            i, q, win = read(z, s, key)
            pool[key] = rate(z, t, i, q, win)
        tests = [("risk", key) for key in keys[1:] + ("direct", "chain")] + [("hazard", "direct")]
        compare(d, z, t, i, s, pool, tests, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "nectarstage.csv", index=False, float_format="%.10f")
    print(table.query('scope=="quiet" and task=="late" and ref=="hazard"').to_string(index=False))


if __name__ == "__main__":
    main()
