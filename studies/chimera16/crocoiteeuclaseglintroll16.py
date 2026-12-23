"""Integrate legal reply intensities over first pair, half-second bin and all 32 ticks."""

import numpy as np
from crocoiteeuclasefoampath16 import G, V
from crocoiteeuclasefoampath16 import store as foam
from crocoiteeuclaseglintrate16 import ALLOW, MODES, ROLE, SPLITS, basis, data, features, load, store


def unlink(p):
    a = p.reshape(len(p), 2, 25, 6)
    m = a.sum(2, keepdims=True)
    q = a.sum(3, keepdims=True) * m / m.sum(3, keepdims=True).clip(1e-20)
    np.testing.assert_allclose(q.sum(2), a.sum(2), atol=1e-10)
    np.testing.assert_allclose(q.sum(3), a.sum(3), atol=1e-10)
    return q.reshape(p.shape)


def paths(path, tm, s):
    p = path[s + "joint_first"]
    joint = p[:, :, None] * tm[s + "response"]
    return dict(full=joint, flat=p[:, :, None] * tm[s + "flat"], unlink=unlink(joint), reverse=joint[:, :, ::-1])


def hazards(raw, role, scale):
    totals = np.einsum("ij,ijk->ik", raw, role)
    lam = np.einsum("ij,ikj->ik", totals, scale)
    survive = np.exp(-np.c_[np.zeros(len(raw)), lam[:, :-1].cumsum(1)])
    full = -np.expm1(-lam)
    # Uniform first tick within each bin leaves 0 to 31 ticks in the final interval.
    partial = 1 - np.divide(full, -32 * np.expm1(-lam / 32), where=lam > 0, out=np.ones_like(full))
    coef = scale * (survive / lam.clip(1e-20))[:, :, None]
    return totals, coef, full, partial.clip(0, 1)


def main():
    b, _, _, _ = load()
    f = data()
    n = len(b["s"])
    fold = {s: b[s + "_te"].argmax(0) for s in SPLITS}
    with np.load(foam("path")) as path, np.load(foam("time")) as tm:
        priors = {s: paths(path, tm, s + "_") for s in SPLITS}
    with np.load(store("rate")) as fit:
        fit = dict(fit)
    out = {}
    q, p = np.where(f["mask"])
    for name in MODES:
        runs = ("full", "flat", "unlink", "reverse") if name in ("clock", "sync") else ("full",)
        for s in SPLITS:
            for run in runs:
                k = s + "_" + name + "_" + run + "_"
                out[k + "second"] = np.zeros((n, 50))
                out[k + "reply"] = np.zeros((n, 10))
                out[k + "gap"] = np.zeros((n, 6, 4))
                x = priors[s][run].sum(2)
                out[k + "law"] = np.c_[1 - x.sum(1), x.reshape(n, 2, 25).sum(2), np.zeros((n, 8))]
        for start in range(0, len(q), 3072):
            r, j = q[start : start + 3072], p[start : start + 3072]
            role = ROLE[j]
            x = features(f, r, j, name)
            side = V[j] // 5
            mask = f["mask"][r] & ALLOW[j]
            for s in SPLITS:
                w = fit[s + "_" + name][fold[s][r]]
                raw = np.exp(np.einsum("ijk,ik->ij", x, w[:, : x.shape[2]])) * mask
                scale = np.exp(np.einsum("ijk,nk->nij", basis(name), w[:, x.shape[2] :]))
                totals, coef, full, part = hazards(raw, role, scale)
                for run in runs:
                    k = s + "_" + name + "_" + run + "_"
                    # Column h corresponds to h complete intervals and one partial interval.
                    m = priors[s][run][r, j, ::-1]
                    later = m[:, ::-1].cumsum(1)[:, ::-1] - m
                    a = coef * (later * full + m * part)[:, :, None]
                    mass = a * totals[:, None, :]
                    np.add.at(out[k + "gap"], r, mass)
                    probs = mass.sum(1)
                    law = out[k + "law"]
                    np.add.at(law, (r, 1 + side), -probs.sum(1))
                    for h in range(4):
                        np.add.at(law, (r, 3 + 4 * side + h), probs[:, h])
                    second = raw * np.einsum("ijk,ik->ij", role, a.sum(1))
                    np.add.at(out[k + "second"], r, second)
                    np.add.at(out[k + "reply"], r, (second * role[:, :, 0]) @ np.eye(10)[G])
        for s in SPLITS:
            for run in runs:
                k = s + "_" + name + "_" + run + "_"
                law = out[k + "law"]
                assert law.min() > -1e-8
                np.testing.assert_allclose(law.sum(1), 1)
                np.testing.assert_allclose(out[k + "gap"].sum(1), law[:, 3:].reshape(n, 2, 4).sum(1), atol=1e-9)
                np.testing.assert_allclose(out[k + "second"].sum(1), law[:, 3:].sum(1), atol=1e-9)
                np.testing.assert_allclose(out[k + "reply"].sum(1), law[:, [3, 7]].sum(1), atol=1e-9)
        print(name)
    np.savez(store("roll"), **out)


if __name__ == "__main__":
    main()
