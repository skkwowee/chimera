"""Turn each disjoint pairing into counts of T and CT first hits.

Given a reciprocal-first matching, orient each of its engagements with
the rate model. Dynamic programming visits each T once, adding either
no fight or one fight against a CT who has not yet been assigned. Sum
both orientations, so no duel is decided by a threshold. Compare with
fair orientations and an inversion control. Verify the counts against
exhaustive enumeration of all 1,546 unoriented partial matchings.
"""

import argparse

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development
from prismboard16 import load
from prismfit16 import SPLITS, held
from prismflow16 import distribute
from prismmatch16 import COUNT, MATCH, law, read
from reticleevent16 import data

STATES = np.arange(32)
SIZE = np.array([i.bit_count() for i in range(32)])
T, C = np.indices((6, 6))
NET = np.eye(11)[5 + T - C].reshape(36, 11)


def counts(odds, p):
    n = len(p)
    # For a subset of CTs already paired, track how many T players
    # dealt the first damage. The remainder were hit by CTs.
    f = np.zeros((n, 32, 6))
    f[:, 0, 0] = 1
    for i in range(5):
        g = f.copy()
        for j in range(5):
            src = STATES[(i >= SIZE) & ((STATES & (1 << j)) == 0)]
            dst = src + (1 << j)
            k = 5 * i + j
            part = f[:, src, : i + 1] * odds[:, k, None, None]
            g[:, dst, : i + 1] += part * (1 - p[:, k, None, None])
            g[:, dst, 1 : i + 2] += part * p[:, k, None, None]
        f = g
    out = np.zeros((n, 6, 6))
    for j in range(6):
        idx = np.arange(j + 1)
        out[:, idx, j - idx] = f[:, j == SIZE, : j + 1].sum(1)
    out /= out.sum((1, 2), keepdims=True)
    return out


def path(split):
    return OUT / f"prismbalance-{split}-local.npz"


def observed(y, hurt):
    a, b = sides(hurt)
    # A same-tick directional tie is resolved in T's favor. No pair
    # is selected with both times absent.
    left = (y & (a <= b)).sum(1)
    right = y.sum(1) - left
    return left, right, (y & (a == b)).any(1)


def build(split):
    z = load()
    a, m = held(split, z)
    b = read(split)
    r = b["r"]
    np.testing.assert_array_equal(r, z["r"][a["use"]])
    _, _, left, right = distribute(z, a, m)
    l, h = sides(np.sqrt(left * right))
    p = l / (l + h).clip(min=1e-60)
    out = {k: np.zeros((len(p), 6, 6)) for k in ["joint", "even"]}
    marginal = np.zeros_like(p)
    for start in range(0, len(p), 640):
        u = slice(start, start + 640)
        q = law(b["joint"][u], b["valid"][u])
        marginal[u] = q @ MATCH
        odds = np.exp(b["joint"][u]) * b["valid"][u]
        for key, v in [("joint", p[u]), ("even", np.full_like(p[u], 0.5))]:
            current = counts(odds, v)
            out[key][u] = current
            np.testing.assert_allclose(current @ np.ones(6) @ np.ones(6), 1)
            np.testing.assert_allclose((current * T).sum((1, 2)), (marginal[u] * v).sum(1), atol=1e-9)
            idx = (T + C).ravel().clip(max=5)
            np.testing.assert_allclose(current.reshape(-1, 36) @ np.eye(6)[idx], q @ COUNT, atol=1e-9)
        if start % 6400 == 0:
            print(split, start, flush=True)
    np.savez(path(split), r=r, who=p, prob=marginal, **out)


def score():
    d = development()[0]
    t = data()
    rows = []
    for split in SPLITS:
        b = read(split)
        with np.load(path(split)) as f:
            r = f["r"]
            a, h, tie = observed(b["y"], t["hurt"][np.searchsorted(t["r"], r)])
            pred = dict(joint=f["joint"], reverse=f["joint"].transpose(0, 2, 1), even=f["even"])
        for label, m in dict(all=r >= 0, unique=~(b["tie"] | tie)).items():
            fr = d.iloc[r[m]]
            w = np.ones(len(fr)) / len(fr)
            for key, proj in [("net", NET), ("counts", np.eye(36))]:
                target = proj[6 * a + h]
                loss = {k: ((v.reshape(-1, 36) @ proj - target) ** 2).sum(1)[m] for k, v in pred.items()}
                for ref in ["reverse", "even"]:
                    old, new = loss[ref], loss["joint"]
                    rows.append(
                        dict(
                            split=split,
                            scope=label,
                            task=key,
                            ref=ref,
                            n=len(fr),
                            base=w @ old,
                            score=w @ new,
                            gain=w @ (old - new),
                            **compare(fr, old - new, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prismbalance.csv", index=False)
    print(df.query("scope=='all' and task=='net'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    if opts.split:
        build(opts.split)
    else:
        if not opts.score:
            for name in SPLITS:
                build(name)
        score()
