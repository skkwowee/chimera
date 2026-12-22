"""Ruby. Paired comparison of lane projections with the original models."""

import pandas as pd
from rubymove16 import MAIN, TEST, path
from rubyscore16 import OUT, SPLITS, compare, development, load, rate, read, targets


def main():
    z, _ = load()
    t = targets(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, w = read(z, s, key, path)
            pool[key] = rate(z, t, i, q, w)
        for key in ("race", "direct", "joint"):
            i, q, w = read(z, s, key)
            pool[key] = rate(z, t, i, q, w)
        compare(
            z,
            d,
            t,
            i,
            s,
            pool,
            [("motion", k) for k in keys[1:] + ("race", "direct", "joint")] + [("static", "race")],
            rows,
        )
    pd.DataFrame(rows).to_csv(OUT / "rubystage.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
