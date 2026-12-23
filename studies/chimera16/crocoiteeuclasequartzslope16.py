"""Calibrate trade and repeat paths conditional on their own confidence.
Fit offset logistic calibration on series-cross-fitted training risks."""

import numpy as np
from crocoiteeuclasequartzadjust16 import FILE as PRIOR
from crocoiteeuclasequartzadjust16 import INNER, OUT, SPLITS, classes, load, transform
from scipy.special import expit, logit

FILE = OUT / "crocoiteeuclasequartzslope-local.npz"


def fit(a, y, b, mode, j):
    def features(x):
        p = x[:, j].clip(1e-10, 1 - 1e-10)
        base = logit(p)
        other = x[:, 2:].sum(1) - p
        multi = logit(x[:, 2:].sum(1).clip(1e-10, 1 - 1e-10))
        return base, np.c_[np.ones(len(x)), (base + 3).clip(-5, 5), (multi + 2).clip(-5, 5), other * 5]

    start, design = features(a)
    test, query = features(b)
    n = {"shift": 1, "tilt": 2, "context": 4, "gentle": 2}[mode]
    design = design[:, :n]
    valid = (a[:, j] > 0) & (a[:, j] < 1)
    design = design[valid]
    beta = np.zeros(n)
    penalty = 100 if mode == "gentle" else 15
    for _ in range(12):
        prob = expit(start[valid] + design @ beta)
        step = np.linalg.solve(
            design.T @ ((prob * (1 - prob))[:, None] * design) + penalty * np.eye(n),
            design.T @ (prob - y[valid, j]) + penalty * beta,
        )
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    assert np.isfinite(beta).all()
    return np.where((b[:, j] > 0) & (b[:, j] < 1), expit(test + query[:, :n] @ beta), b[:, j])


def main():
    b, z, _, _ = load()
    target, tie = classes(b, z)
    out = {}
    with np.load(INNER) as a, np.load(PRIOR) as f:
        for split in SPLITS:
            key = split + "_"
            nested = a[split]
            outer = transform(a[key + "outer"])
            for name in ("rawplain", "mixplain", "mixconditional", "mixall"):
                out[key + name] = f[key + name]
            for j, (tr, te) in enumerate(zip(b[key + "tr"], b[key + "te"], strict=True)):
                use = tr & ~tie
                train = transform(nested[j, use].astype(float))[1][:, :, 0]
                test = outer[1][te, :, 0]
                for mode in ("shift", "tilt", "context", "gentle"):
                    t = fit(train, target[use], test, mode, 2)
                    s = fit(train, target[use], test, mode, 3)
                    for kind in ("trade", "pair", "hold"):
                        v = test.copy()
                        if kind == "trade":
                            v *= ((1 - t) / (1 - test[:, 2]))[:, None]
                            v[:, 2] = t
                        else:
                            start = 2 if kind == "hold" else 0
                            active = test[:, start:].sum(1)
                            rest = active - test[:, 2] - test[:, 3]
                            change = (t + s) - (test[:, 2] + test[:, 3])
                            scale = np.where(rest > 1e-12, np.minimum(1, 0.90 * rest / change.clip(1e-100)), 0)
                            v[:, start:] *= (1 - change * scale / rest.clip(1e-100))[:, None]
                            v[:, 2] = test[:, 2] + scale * (t - test[:, 2])
                            v[:, 3] = test[:, 3] + scale * (s - test[:, 3])
                        name = key + kind + mode
                        if name not in out:
                            out[name] = np.full(target.shape, np.nan)
                        out[name][te] = v
            print(split, flush=True)
    for v in out.values():
        assert np.isfinite(v).all() and v.min() >= 0
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-8)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
