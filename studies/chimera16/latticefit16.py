"""Exact conditional likelihood for disjoint personal engagements.

Train every fold on the likelihood of a complete observed matching.
One shared logit per possible pair, using the identical cutoff features
and slope penalty as prismmatch. A separate variant also fits an offset
per additional fight count. Forward and reverse dynamic programming
uses 32 subsets and returns both pair and count expectations. Verify
on random and held examples by direct summation over 1,546 matchings.
"""

import argparse
import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from prismmatch16 import BITS, CODE, COUNT, MATCH, features, read, truth
from reticleevent16 import data
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from strandfit16 import SPLITS
from volleyfirst16 import folds


def compiler():
    with TemporaryDirectory(prefix="chimera-match-") as p:
        lib = Path(p) / "lattice.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("lattice16.cpp")),
                "-o",
                str(lib),
            ],
            timeout=30,
            check=True,
        )
        module = ctypes.CDLL(str(lib))
        ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        fn = module.pairs
        fn.argtypes = [ctypes.c_size_t, ptr, ptr, ptr, ptr, ptr]
        fn.restype = None

    def run(score, valid, offset):
        n = len(score)
        assert valid.shape == score.shape == (n, 25) and offset.shape == (6,)
        N = (n + 31) // 32 * 32
        odds = np.zeros((N, 25))
        np.exp(score, out=odds[:n], where=valid)
        packed = np.ascontiguousarray(odds.reshape(-1, 32, 25).swapaxes(1, 2))
        grad = np.zeros_like(packed)
        count = np.zeros((N // 32, 6, 32))
        log = np.empty(N)
        fn(N, packed, np.ascontiguousarray(np.exp(offset), dtype=float), grad, count, log)
        return log[:n], grad.transpose(0, 2, 1).reshape(-1, 25)[:n], count.transpose(0, 2, 1).reshape(-1, 6)[:n]

    return run


def check(fn, score, valid, extra):
    s = score @ MATCH.T + extra @ COUNT.T
    s[((~valid) @ BITS)[:, None] & CODE != 0] = -np.inf
    p = softmax(s, axis=1)
    z, g, c = fn(score, valid, extra)
    np.testing.assert_allclose(z[: len(s)], logsumexp(s, axis=1), atol=1e-10)
    np.testing.assert_allclose(g, p @ MATCH, atol=1e-10)
    np.testing.assert_allclose(c, p @ COUNT, atol=1e-10)


def path(split, mode):
    return OUT / f"latticefit-{mode}-{split}-local.npz"


def train(x, valid, y, fn, extra):
    n = len(x)
    flat = x.reshape(n * 25, -1)
    target = y.ravel()
    k = flat.shape[1]
    size = y.sum(1)
    totals = np.bincount(size, minlength=6)
    moment = flat[target].sum(0)
    gram = flat[target].T @ flat[target] + 0.003 * (flat.T @ flat)
    penalty = 10 * np.ones(k)
    penalty[0] = 0
    init = np.zeros(k)
    init[0] = np.log(target.sum() / valid.sum())
    pre = np.linalg.inv(np.linalg.cholesky(gram + np.diag(penalty))).T
    scale = 1 / np.sqrt(totals[2:] + 10)

    def loss(u):
        beta = init + pre @ u[:k]
        off = np.zeros(6)
        if extra:
            off[2:] = scale * u[k:]
        score = (flat @ beta).reshape(n, 25)
        log, prob, counts = fn(score, valid, off)
        a = log.sum() - moment @ beta - totals @ off + 0.5 * ((beta**2) @ penalty + 10 * off @ off)
        b = (prob.ravel() @ flat - moment + penalty * beta) @ pre
        if extra:
            b = np.r_[b, (counts.sum(0) - totals + 10 * off)[2:] * scale]
        return a, b

    result = minimize(
        loss, np.zeros(k + 4 * int(extra)), jac=True, method="L-BFGS-B", options=dict(maxiter=75, ftol=1e-10, gtol=1e-5)
    )
    assert abs(result.jac).max() < 0.02, (result.message, abs(result.jac).max())
    beta = init + pre @ result.x[:k]
    off = np.zeros(6)
    if extra:
        off[2:] = scale * result.x[k:]
    return beta, off, result.nfev


def build(split, mode):
    d = development()[0]
    t = data()
    r = t["r"]
    y = truth(t)[0]
    x, valid = features(r)
    x = np.concatenate([valid[:, :, None], x], axis=2)
    fn = compiler()
    rng = np.random.default_rng(9)
    check(fn, rng.normal(0, 2, (97, 25)), valid[:97], rng.normal(size=6))
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    pred = np.zeros(valid.shape)
    offset = np.zeros((len(r), 6))
    for j, (a, b) in enumerate(groups):
        beta, delta, calls = train(x[a], valid[a], y[a], fn, mode == "count")
        pred[b] = x[b] @ beta
        offset[b] = delta
        if j % 10 == 0:
            check(fn, pred[b][:77], valid[b][:77], delta)
            print(split, j, calls, delta.round(3), flush=True)
    np.savez(path(split, mode), r=r[use], score=pred[use], delta=offset[use])


def law(v, m):
    s = v["score"][m] @ MATCH.T + v["delta"][m] @ COUNT.T
    s[((~v["valid"][m]) @ BITS)[:, None] & CODE != 0] = -np.inf
    return softmax(s, axis=1)


def bank(split, mode):
    b = read(split)
    if mode == "prior":
        b.update(score=b["joint"], delta=np.zeros((len(b["r"]), 6)))
    else:
        with np.load(path(split, mode)) as f:
            np.testing.assert_array_equal(f["r"], b["r"])
            b.update(score=f["score"], delta=f["delta"])
    return b


def score(modes):
    d = development()[0]
    rows = []
    for split in SPLITS:
        losses = {}
        for mode in ["prior", *modes]:
            z = bank(split, mode)
            r = z["r"]
            fr = d.iloc[r]
            parts = []
            for s in range(0, len(r), 384):
                m = slice(s, s + 384)
                p = law(z, m)
                v = p @ MATCH
                count = p @ COUNT
                correct = p[np.arange(len(p)), z["ids"][m]]
                parts.append(
                    dict(
                        pair=((v - z["y"][m]) ** 2).sum(1),
                        counts=((count - COUNT[z["ids"][m]]) ** 2).sum(1),
                        exact=(p * p).sum(1) - 2 * correct + 1,
                        any=(p[:, 0] - (z["ids"][m] == 0)) ** 2,
                        nll=-np.log(correct.clip(min=1e-50)),
                        prob=v,
                        size=count,
                    )
                )
            vals = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
            np.savez(OUT / f"latticefit-{mode}-{split}-scores-local.npz", r=r, **vals)
            losses[mode] = vals
        w = np.ones(len(fr)) / len(fr)
        for key in modes:
            for ref in ["prior", "exact"] if key == "count" and "exact" in modes else ["prior"]:
                for task in ["pair", "exact", "counts", "any", "nll"]:
                    a = losses[ref][task]
                    b = losses[key][task]
                    rows.append(
                        dict(
                            split=split,
                            ref=ref,
                            model=key,
                            task=task,
                            n=len(r),
                            base=w @ a,
                            score=w @ b,
                            gain=w @ (a - b),
                            **compare(fr, a - b, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "latticefit.csv", index=False)
    print(df.query("split=='strict' or task=='exact'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--mode", choices=["exact", "count"])
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    modes = [opts.mode] if opts.mode else ["exact", "count"]
    if opts.split:
        for name in modes:
            build(opts.split, name)
    else:
        if not opts.score:
            for name in modes:
                for split in SPLITS:
                    build(split, name)
        score(modes)
