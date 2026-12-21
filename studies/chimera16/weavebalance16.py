"""Retain independently estimated player risks in the coupled loss model.

Match first moments by modifying only the ten player intercepts per
pause, preserving all learned pair coefficients. Solve the convex dual
by Newton steps. The Hessian is the covariance of the ten binary losses.
Use no realized outcomes in balancing. Compare shuffled links between
living teammates with exactly the same marginal probabilities.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from gapfresh16 import rotate
from history16 import OUT, development
from ripplegrid16 import read
from scipy.special import expit
from weavefit16 import SPLITS, bank, distribution, losses
from weavegrid16 import BITS, LINKS, SETS, U, V, load


def balance(raw, terms, live):
    target = expit(raw) * live
    u = raw.copy()
    diag = np.arange(10)
    trace = []
    for _ in range(45):
        p = distribution(u, terms, live)
        mean = p @ SETS
        error = target - mean
        trace.append(abs(error).max())
        if trace[-1] < 1e-8:
            return u, len(trace)
        second = np.zeros((len(u), 10, 10))
        second[:, U, V] = second[:, V, U] = p @ LINKS
        second[:, diag, diag] = mean + (~live) * 1.0
        cov = second - mean[:, :, None] * mean[:, None, :]
        cov[:, diag, diag] += 1e-9
        shift = np.linalg.solve(cov, error[:, :, None])[:, :, 0]
        u += shift / np.maximum(1, abs(shift).max(1, keepdims=True) / 1.5)
    raise AssertionError(trace)


def shuffled(terms, live):
    peer = rotate(live)
    q = np.arange(len(peer))[:, None]
    board = np.zeros((len(peer), 10, 10))
    board[:, U, V] = board[:, V, U] = terms
    return board[q, peer[:, U], peer[:, V]]


def path(split):
    return OUT / f"weavebalance-{split}-local.npz"


def readjust(split, t):
    with np.load(path(split)) as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(t[k], f[k])
        return dict(f)


def fit(split, t, g):
    z = bank(split, t)
    idx = np.flatnonzero(z["use"])
    out = {}
    for key in ["matched", "permuted"]:
        actual = z["terms"] if key == "matched" else shuffled(z["terms"], g["live"])
        unary = np.zeros_like(z["plain"])
        times = []
        for s in range(0, len(idx), 256):
            u = idx[s : s + 256]
            unary[u], steps = balance(z["plain"][u], actual[u], g["live"][u])
            times.append(steps)
        print(split, key, max(times), flush=True)
        out[key] = unary
    np.savez(path(split), r=t["r"], tick=t["tick"], **out)


def score(d, t, g):
    rows = []
    for split in SPLITS:
        z = bank(split, t)
        adjust = readjust(split, t)
        idx = np.flatnonzero(z["use"])
        result = {}
        code = (t["lag"] <= 192) @ BITS
        for key in ["plain", "joint", "matched", "permuted"]:
            raw = []
            for s in range(0, len(idx), 512):
                u = idx[s : s + 512]
                live = g["live"][u]
                terms = None if key == "plain" else z["terms"][u]
                if key == "permuted":
                    terms = shuffled(terms, live)
                unary = (z if key in z else adjust)[key][u]
                p = distribution(unary, terms, live)
                if key != "joint":
                    np.testing.assert_allclose(p @ SETS, expit(z["plain"][u]) * live, rtol=0, atol=1e-8)
                raw.append(losses(p, code[u], SETS[code[u]], live, g["involved"][u]))
            result[key] = {k: np.concatenate([v[k] for v in raw]).astype(float) for k in raw[0]}
        for ref in ["plain", "joint", "permuted"]:
            for k in ["set", "nll", "miss", "counts", "margin"]:
                old = result[ref][k]
                new = result["matched"][k]
                stat = compare(d.iloc[t["r"][idx]], old - new, np.ones(len(idx)) / len(idx))
                rows.append(
                    dict(
                        split=split,
                        task=k,
                        ref=ref,
                        model="matched",
                        n=len(idx),
                        base=old.mean(),
                        score=new.mean(),
                        gain=(old - new).mean(),
                        **stat,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "weavebalance.csv", index=False)
    print(
        df.query("split=='strict' and (task=='set' or ref=='plain')")[
            ["task", "ref", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    t = read()
    g = load(t)
    if args.split:
        fit(args.split, t, g)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, t, g)
    score(development()[0], t, g)


if __name__ == "__main__":
    main()
