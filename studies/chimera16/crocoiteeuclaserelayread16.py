"""Keep no-hit cases and average over matching rounds before series resampling."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import OUT, SPLITS, panel, store


def scopes(a):
    reliable = ~a["missing"]
    quiet = reliable & a["hidden"] & a["held"]
    return dict(
        all=reliable,
        quiet=quiet,
        multi=quiet & a["multi"],
        step=quiet & a["step"] & ~a["fire"],
        shot=quiet & a["fire"],
        near=quiet & (a["dist"] <= 1100),
        far=quiet & (a["dist"] > 1100),
        covered=quiet & a["covered"],
        free=quiet & ~a["covered"],
    )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    tests = [
        ("motion", "base"),
        ("team", "totals"),
        ("sound", "team"),
        ("step", "team"),
        ("fire", "team"),
        ("wrong", "sound"),
        ("binary", "sound"),
        ("sound", "fire"),
        ("sound", "step"),
    ]
    with np.load(store("grid")) as n, np.load(store("pair")) as a, np.load(store("net")) as net:
        r = n["r"][a["i"]]
        for split in SPLITS:
            k = split + "_"
            loss = {key[len(k) :]: (net[key] - net["y"]) ** 2 for key in net if key.startswith(k)}
            for name, mask in scopes(a).items():
                compare(rows, d, r, mask, 0, name, split, loss, tests, ["align", "turn", "hit"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserelayread.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
