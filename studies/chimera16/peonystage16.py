"""Peony. Evaluate the incoming fire forecast including quiet helpers.
Primary quiet full compares Bridge versus Separate. All clocks retained
through eligibility, including deaths and rounds ending without a kill.
Series bootstrap holds development predictions fixed.
"""

import pandas as pd
from peonybridge16 import MAIN, TEST, path
from peonyscore16 import OUT, SPLITS, compare, development, load, rate, read, targets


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
        for key in ("direct", "chase"):
            i, q, win = read(z, s, key)
            pool[key] = rate(z, t, i, q, win)
        tests = [("bridge", key) for key in keys[1:] + ("direct", "chase")] + [("separate", "direct")]
        compare(d, z, t, i, s, pool, tests, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "peonystage.csv", index=False, float_format="%.10f")
    print(table.query('scope=="quiet" and task=="full" and ref=="separate"').to_string(index=False))


if __name__ == "__main__":
    main()
