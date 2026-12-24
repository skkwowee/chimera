"""Freeze the first raw threshold crossing, calibrate on nested training-series alerts only."""

import numpy as np
from crocoiteeuclasetwillnest16 import data, folds, panel, ply, read, store, weave
from scipy.special import expit, logit


def train(x, y, offset, pen):
    w = np.zeros(x.shape[1])
    for _ in range(20):
        p = expit(x @ w + offset)
        d = np.linalg.solve((x.T * (p * (1 - p))) @ x + np.diag(pen), x.T @ (p - y) + w * pen)
        w -= d
        if np.linalg.norm(d) < 1e-8:
            break
    assert np.linalg.norm(d) < 1e-6
    return w


def main():
    b, d, *_ = data()
    h = read("data", weave)
    s = read("state", store)
    z = read("nest", store)
    x, xp, i, _, pair = panel(h, s)
    n = int(h["size"])
    r = h["r"][:n]
    i = i[i < n]
    xp = xp[: len(i)]
    x = x[:n]
    tick = h["tick"][i]
    rnd = r[i]
    start = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    count = np.bincount(i)
    ref = read("allocate", ply)
    np.testing.assert_array_equal(ref["y"], pair[: len(i)])
    mass = read("late", ply)
    nav = read("aim", ply)
    ix = np.flatnonzero(h["u"] < 5)[: len(i)]
    hidden = nav["blocked"][ix]
    inner = z["inner"][:n]
    out = {}

    def calls(q, eligible, cut):
        ids = np.flatnonzero(eligible[i] & (count[i] > 1) & (q >= cut))
        order = ids[np.lexsort((ids, -q[ids], tick[ids], rnd[ids]))]
        return order[np.unique(rnd[order], return_index=True)[1]]

    def cov(q, idx, fast):
        return np.c_[
            np.ones(len(idx)),
            logit(q[idx]),
            fast[i[idx]],
            np.log(count[i[idx]]),
            hidden[idx],
            xp[idx, -2:].max(1),
            h["rich"][i[idx], 9],
        ]

    for k, tr, te in folds(b, h["src"]):
        raw = mass[k + "focuschain"][i] * ref[k + "route"]
        outer = mass[k + "focusfast"]
        for cut in [0.4, 0.5, 0.6]:
            a = calls(raw, np.ones(n, bool), cut)
            prefix = k + str(int(cut * 10))
            out[prefix + "ids"] = a
            out[prefix + "raw"] = raw[a]
            for name in ["bias", "slope", "context"]:
                out[prefix + name] = np.full(len(a), np.nan)
        for fold, mask in enumerate(tr):
            take = te[:n] == fold
            if not take.any():
                continue
            assert not np.intersect1d(r[take], r[mask[:n]]).size

            def coeff(tag, k=k, fold=fold):
                return np.vstack([z[k + str(g) + tag][fold] for g in range(3)])

            def prob(tag, coeff=coeff):
                c = coeff(tag)[inner]
                return expit(c[:, 0] + (x * c[:, 1:]).sum(1))

            fast = prob("fast")
            delayed = (1 - fast) * prob("cond")
            score = (xp * coeff("pair")[inner[i], 1:]).sum(1)
            p = np.exp(score - np.maximum.reduceat(score, start)[i])
            q = delayed[i] * p / np.add.reduceat(p, start)[i]
            for cut in [0.4, 0.5, 0.6]:
                prefix = k + str(int(cut * 10))
                a = out[prefix + "ids"]
                test = take[i[a]]
                if not test.any():
                    continue
                idx = calls(q, mask[:n], cut)
                assert not np.intersect1d(rnd[a[test]], rnd[idx]).size
                fit = cov(q, idx, fast)
                val = cov(raw, a[test], outer)
                for name, size in [("bias", 1), ("slope", 2), ("context", 7)]:
                    penalty = np.r_[1.0, np.full(size - 1, 5.0)]
                    c = train(fit[:, :size], pair[idx], fit[:, 1], penalty)
                    out[prefix + name][test] = expit(val[:, 1] + val[:, :size] @ c)
        print(k, flush=True)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(store("cal"), **out)


if __name__ == "__main__":
    main()
