"""Compare stale, refreshed and innovation odds at matched clocks."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitephenakitefit16 import FILE as FIT
from crocoitephenakitefit16 import PRICE, STATE, development, odds, sample
from crocoitephenakitenet16 import FILE as NET
from crocoitephenakitenet16 import TICKS
from scipy.special import expit


def expectation(a, p):
    q, u = a["q"], a["u"]
    sign = np.where(u < 5, -1.0, 1.0)
    hp = a["hp"][q, 0, u] / 100
    return np.column_stack([np.bincount(q, weights=sign * hp * v) for v in p[:, :4].T])


def predictions(a, f, b, n, split):
    key = split + "_"
    base = odds(b[key + "combat"])[:, None]
    delta = a["effects"][:, :, 0]
    death = a["effects"][:, :, 1]
    pp = {k[len(key) :]: f[k] for k in f.files if k.startswith(key) and "coef" not in k}
    pp.update(
        stale=expit(base + delta * 0),
        one=expit(base + delta),
        half=expit(base + 0.5 * delta),
        live=expit(base + death),
        reverse=expit(base - delta),
    )
    for mode in ("full", "base", "solo", "mute", "direct", "state", "wrong"):
        e = expectation(n, n[key + mode])
        pp["surprise_" + mode] = expit(base + delta - e)
        if mode == "full":
            pp["partial"] = expit(base + delta - 0.5 * e)
            pp["plus"] = expit(base + delta + e)
    return pp


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(STATE) as a, np.load(FIT) as f, np.load(PRICE) as b, np.load(NET) as n:
        s = a["s"]
        for h in (f, b, n):
            np.testing.assert_array_equal(s, h["s"])
        np.testing.assert_array_equal(a["hp"], n["hp"])
        np.testing.assert_allclose(expectation(n, n["y"]), a["effects"][:, :, 0], atol=2e-7)
        q, j = np.where(a["ok"])
        y = a["y"][q]
        meta = dict(r=z["r"][s])
        groups = units(meta, q, dict(all=q >= 0, **{str(t): j == k for k, t in enumerate(TICKS)}))
        for split in ("strict", "teams", "maps"):
            pp = predictions(a, f, b, n, split)
            cost = {k: (p[q, j] - y)[:, None] ** 2 for k, p in pp.items()}
            for ref, names in (
                (
                    "one",
                    [
                        "stale",
                        "live",
                        "half",
                        "reverse",
                        "one",
                        "fresh",
                        "paired",
                        "hp",
                        "counts",
                        "owner",
                        "aim",
                        "surprise_full",
                        "partial",
                        "plus",
                    ],
                ),
                (
                    "fresh",
                    ["fresh", "old", "paired", "one", "stale", "counts", "owner", "aim", "direct_counts", "direct_aim"],
                ),
                ("counts", ["counts", "hp", "owner", "gear", "aim", "one", "direct_counts"]),
                ("surprise_full", [k for k in pp if k.startswith("surprise_")]),
            ):
                score(rows, d, groups, split, ref, {k: cost[k] for k in names}, ["win"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
