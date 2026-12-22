"""Sapphire. Test role-specific responses after removing one potential victim."""

import pandas as pd
from sapphirescore16 import OUT, SPLITS, compare, development, load, rate, read, targets
from sapphirespan16 import MAIN, TEST, path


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
        for key in ("relay", "direct", "joint"):
            i, q, w = read(z, s, key)
            pool[key] = rate(z, t, i, q, w)
        compare(
            z,
            d,
            t,
            i,
            s,
            pool,
            [("pressure", k) for k in keys[1:] + ("relay", "direct", "joint")] + [("localpair", "relay")],
            rows,
        )
    pd.DataFrame(rows).to_csv(OUT / "sapphirestage.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
