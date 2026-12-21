"""Exact forecasts of reciprocal first encounters over the next three seconds.

A match is an opposing pair whose first personal firearm damage event is
with each other. Either one may deal it. Another player may act first
elsewhere. Break equal ticks by ascending unordered pair index, with a
sensitivity excluding tied clocks. Include all 1,546 legal partial
matchings of five against five. Empty means no opposing firearm damage.

At training time model whether a pair is matched given the other matches
by omitting pairs taken elsewhere. At inference enumerate all matchings,
masking dead players. Compare with independent logits trained on the
same predictors and their exact projection onto legal matchings. Only
outcome construction and training access the actual match identities.
"""

import argparse
from itertools import combinations, permutations

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from reticleevent16 import data
from scipy.special import expit, softmax
from strandfit16 import SPLITS
from volleyfirst16 import folds


def catalog():
    records = []
    for k in range(6):
        for left in combinations(range(5), k):
            for right in permutations(range(5), k):
                a = np.zeros(25)
                for i, j in zip(left, right, strict=True):
                    a[5 * i + j] = 1
                records.append(a)
    return np.stack(records)


MATCH = catalog()
assert MATCH.shape == (1546, 25)
COUNT = np.eye(6)[MATCH.sum(1).astype(int)]
BITS = 2 ** np.arange(25)
CODE = (MATCH @ BITS).astype(int)
ORDER = CODE.argsort()


def truth(t):
    a, b = sides(t["hurt"])
    first = np.minimum(a, b)
    raw = first.reshape(-1, 5, 5)
    tick = raw * 32 + np.arange(25).reshape(5, 5)

    def earliest(x, axis):
        return (x == x.min(axis, keepdims=True)) & (raw <= 192)

    y = (earliest(tick, 1) & earliest(tick, 2)).reshape(-1, 25)
    tied = (earliest(raw, 1).sum(1) > 1).any(1) | (earliest(raw, 2).sum(2) > 1).any(1)
    ids = ORDER[np.searchsorted(CODE[ORDER], y @ BITS)]
    np.testing.assert_array_equal(MATCH[ids], y)
    np.testing.assert_array_equal(ids > 0, first.min(1) <= 192)
    return y, ids, tied


def features(r):
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        s = f["state"]
        u = f["forward"]
        c = f["cue"]
        side = f["side"]
        valid = sides(f["valid"])[0]

    # Exchange the two sides without changing the design.
    def sym(a):
        l, h = sides(a)
        return l + h

    near = s[:, :, 0]
    aim = s[:, :, 2]
    seen = s[:, :, 9]
    ready = s[:, :, 16]
    p = aim * ready
    base = np.stack(
        [
            near,
            near**2,
            aim,
            near * aim,
            aim * s[:, :, 3],
            seen,
            seen * p,
            seen * aim,
            s[:, :, 13],
            s[:, :, 15],
            s[:, :, 22] * near,
            p * near,
            near * ready,
            near * c[:, :, 2],
            c[:, :, 4],
            c[:, :, 6],
            c[:, :, 8],
            u[:, :, 0],
            u[:, :, 1] * near,
            side[:, :, 0] * aim,
            side[:, :, 0] * near,
            side[:, :, 2],
            s[:, :, 7] * near,
        ],
        axis=2,
    )
    x = sym(base)
    return x.astype(float), valid


def path(split):
    return OUT / f"prismmatch-{split}-local.npz"


def build(split):
    d = development()[0]
    t = data()
    r = t["r"]
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    y, ids, tie = truth(t)
    x, valid = features(r)
    own = y.reshape(-1, 5, 5)
    open_pair = ~(own.any(1, keepdims=True) | own.any(2, keepdims=True)).reshape(-1, 25)
    assert not (y & ~valid).any()
    row, col = np.where(valid)
    train = x[row, col]
    label = y[row, col]
    possible = label | open_pair[row, col]
    out = {k: np.zeros(y.shape) for k in ["plain", "joint"]}
    for it, (a, b) in enumerate(groups):
        tr = a[row]
        for key, mask in [("plain", tr), ("joint", tr & possible)]:
            fit = fitlog(train[mask], label[mask], 0.1)
            out[key][b] = x[b] @ fit.coef_[0] + fit.intercept_[0]
        if it % 10 == 0:
            print(split, it, flush=True)
    np.savez(
        path(split),
        r=r[use],
        y=y[use],
        ids=ids[use],
        tie=tie[use],
        valid=valid[use],
        **{k: v[use] for k, v in out.items()},
    )


def law(score, valid):
    p = score @ MATCH.T
    invalid = (~valid) @ BITS
    p[(invalid[:, None] & CODE) != 0] = -np.inf
    q = softmax(p, axis=1)
    np.testing.assert_allclose(q.sum(1), 1)
    return q


def read(split):
    with np.load(path(split)) as f:
        return dict(f)


def process(split):
    z = read(split)
    y = z["y"]
    r = z["r"]
    ids = z["ids"]
    out = {}
    for key in ["independent", "projected", "joint"]:
        if key == "independent":
            v = expit(z["plain"]) * z["valid"]
            correct = np.where(y, v, 1 - v).prod(1)
            exactly = ((1 - v) ** 2 + v**2).prod(1) - 2 * correct + 1
            empty = (1 - v).prod(1)
            pmf = np.zeros((len(r), 26))
            pmf[:, 0] = 1
            for j in range(25):
                a = v[:, j, None]
                pmf = pmf * (1 - a) + np.roll(pmf, 1, axis=1) * a
            counts = (pmf**2).sum(1) - 2 * pmf[np.arange(len(r)), y.sum(1)] + 1
        else:
            parts = []
            for s in range(0, len(r), 512):
                u = slice(s, s + 512)
                p = law(z["joint" if key == "joint" else "plain"][u], z["valid"][u])
                q = p[np.arange(len(p)), ids[u]]
                parts.append(
                    (p @ MATCH, p[:, 0], q, (p**2).sum(1) - 2 * q + 1, ((p @ COUNT - COUNT[ids[u]]) ** 2).sum(1))
                )
            v, empty, correct, exactly, counts = [np.concatenate(a) for a in zip(*parts, strict=True)]
        out[key] = dict(
            exact=exactly,
            count=counts,
            any=(empty - (ids == 0)) ** 2,
            pair=((v - y) ** 2).sum(1),
            nll=-np.log(correct.clip(min=1e-30)),
        )
        z[key + "_prob"] = v
        z[key + "_empty"] = empty
    np.savez(OUT / f"prismmatch-{split}-scores-local.npz", **z)
    return z, out


def score():
    rows = []
    d = development()[0]
    for split in SPLITS:
        z, out = process(split)
        r = z["r"]
        for scope, m in dict(all=r >= 0, unique=~z["tie"]).items():
            fr = d.iloc[r[m]]
            w = np.ones(len(fr)) / len(fr)
            for ref, k in [("independent", "projected"), ("projected", "joint"), ("independent", "joint")]:
                for task in out[k]:
                    a, b = out[ref][task][m], out[k][task][m]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            ref=ref,
                            model=k,
                            task=task,
                            n=len(fr),
                            multiple=(z["y"][m].sum(1) >= 2).sum(),
                            base=w @ a,
                            score=w @ b,
                            gain=w @ (a - b),
                            **compare(fr, a - b, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "prismmatch.csv", index=False)
    print(
        df.query("split=='strict' and scope=='all'")[
            ["ref", "model", "task", "multiple", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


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
