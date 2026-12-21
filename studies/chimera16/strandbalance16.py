"""Pairwise dependence at fixed player risks on regular 5s clocks.

The scores for 1,024 slot subsets are normalized exactly. Recenter
all ten player intercepts by Newton steps to match the independent
forecasts within 1e-8. In a second fit-free control cycle both endpoints
of each learned interaction within the current teams, again matching
all individual risks. No test labels enter either adjustment.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from scipy.special import expit
from strandfit16 import SPLITS, append, bank, evaluate
from strandgrid16 import grid
from weavebalance16 import balance, shuffled
from weavefit16 import distribution
from weavegrid16 import SETS


def path(split):
    return OUT / f"strandbalance-{split}-local.npz"


def load(split):
    with np.load(path(split)) as f:
        return dict(f)


def match(base, terms, live, ix):
    out = np.zeros_like(live, dtype=float)
    steps = []
    for start in range(0, len(ix), 384):
        u = ix[start : start + 384]
        out[u], k = balance(base[u], terms[u], live[u])
        steps.append(k)
        p = distribution(out[u], terms[u], live[u])
        np.testing.assert_allclose(p @ SETS, expit(base[u]) * live[u], atol=1e-8, rtol=0)
    print("iterations", max(steps), flush=True)
    return out


def fit(split, g):
    z = bank(split)
    live = g["live"]
    ix = np.flatnonzero(z["use"])
    out = {}
    for name, terms in [("matched", z["terms"]), ("wrong", shuffled(z["terms"], live))]:
        out[name] = match(z["plain"], terms, live, ix)
    np.savez(path(split), use=z["use"], **out)


def score(g):
    rows = []
    d = development()[0]
    for split in SPLITS:
        z = bank(split)
        k = load(split)
        ix = np.flatnonzero(z["use"])
        np.testing.assert_array_equal(z["use"], k["use"])
        new = evaluate(g, ix, k["matched"], z["terms"])
        for name, unary, terms in [
            ("plain", z["plain"], None),
            ("joint", z["joint"], z["terms"]),
            ("wrong", k["wrong"], shuffled(z["terms"], g["live"])),
        ]:
            old = evaluate(g, ix, unary, terms)
            if name != "joint":
                np.testing.assert_allclose(old["player"], new["player"], atol=2e-8, rtol=0)
            append(rows, split, d, g, ix, old, new, name, "matched", split == "strict")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "strandbalance.csv", index=False)
    print(
        df.query("split=='strict' and (task=='margin' or task=='set') and scope in ['all','cold']")[
            ["scope", "ref", "task", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    g = grid()
    if args.split:
        fit(args.split, g)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, g)
    score(g)


if __name__ == "__main__":
    main()
