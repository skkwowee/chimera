"""Conditional choice of a directed pair. For shots without victim supervision
sum probability over every living opponent of the known shooter. Use the same
feature scaling per fold. Scores are conditional on one next shooter.
"""

import numpy as np
import pandas as pd
from gapname16 import dataset
from history16 import OUT, folds
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler


def grouped(score, start, g):
    a = score - np.maximum.reduceat(score, start)[g]
    z = np.log(np.add.reduceat(np.exp(a), start))
    return a - z[g]


def objective(x, g, allowed):
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    assert np.array_equal(g[start], np.arange(len(start)))
    assert np.logical_or.reduceat(allowed, start).all()

    def loss(beta):
        score = x @ beta
        logp = grouped(score, start, g)
        restricted = np.where(allowed, logp, -np.inf)
        logq = grouped(restricted, start, g)
        grad = x.T @ (np.exp(logp) - np.exp(logq)) / len(start)
        ix = np.maximum.reduceat(np.where(allowed, np.arange(len(g)), -1), start)
        return (logq[ix] - logp[ix]).mean() + 0.005 * (beta @ beta), grad + 0.01 * beta

    return loss


def check():
    rng = np.random.default_rng(16)
    g = np.repeat(np.arange(3), [2, 4, 3])
    x = rng.normal(size=(9, 4))
    f = objective(x, g, np.array([1, 0, 0, 1, 1, 0, 1, 0, 0], bool))
    b = rng.normal(size=4)
    approx = np.array([(f(b + t)[0] - f(b - t)[0]) / 2e-5 for t in np.eye(4) * 1e-5])
    np.testing.assert_allclose(approx, f(b)[1], atol=1e-7)


def main():
    check()
    d, _, r, shot, target, actor, victim, e, i, j, _, _, features, label = dataset()
    first = shot.min(1)
    unique = (first <= 192) & ((shot == first[:, None]).sum(1) == 1)
    shooter = actor[e] == i
    assert unique[target].all()
    x = features["state"]
    rows = []
    for split in ("teams", "maps"):
        z = np.load(OUT / f"gapname-{split}-local.npz")
        calls = np.searchsorted(r, z["r"])
        np.testing.assert_array_equal(r[calls], z["r"])
        need = np.isin(e, calls)
        designs = dict(
            pair=(target, label),
            shooter=(unique, shooter),
            mixed=(unique, np.where(target[e], label, shooter)),
            later=(unique & (first >= 32), np.where(target[e], label, shooter)),
        )
        preds = {key: np.full(len(e), np.nan) for key in designs}
        for _, _, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr)
            b = need & np.isin(r, te)[e]
            if not b.any():
                continue
            assert not set(d.series.iloc[r[train]]) & set(d.series.iloc[r[e[b]]])
            sc = StandardScaler().fit(x[(train & unique)[e]])
            xb = sc.transform(x[b])
            for key, (use, allow) in designs.items():
                valid = train & use
                a = valid[e]
                g = valid.cumsum()[e[a]] - 1
                fun = objective(sc.transform(x[a]), g, allow[a])
                result = minimize(fun, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 100})
                assert result.success, result.message
                assert np.isnan(preds[key][b]).all()
                preds[key][b] = xb @ result.x
        group = pd.factorize(d.series.iloc[r[calls]])[0]
        n = group.max() + 1
        w = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=5000)
        archive = {}
        for key, s in preds.items():
            assert np.isfinite(s[need]).all()
            scores = np.full((len(calls), 10, 10), -np.inf)
            lookup = np.full(len(r), -1)
            lookup[calls] = np.arange(len(calls))
            scores[lookup[e[need]], i[need], j[need]] = s[need]
            prob = np.exp(scores - scores.max((1, 2), keepdims=True))
            prob /= prob.sum((1, 2), keepdims=True)
            archive[key] = prob
            marginal = prob.sum(2)
            top = prob.reshape(len(calls), -1).argmax(1)
            u = unique[calls]
            t = target[calls]
            actual = actor[calls]
            correct = u & (actual == marginal.argmax(1))
            exact = t & (actual == top // 10) & (victim[calls] == top % 10)
            loss = -np.log(marginal[u, actual[u]])
            if key == "pair":
                baseline = correct
                reference = loss
            diff = correct.astype(int) - baseline
            boot = w @ np.bincount(group, diff) / (w @ np.bincount(group))
            change = w @ np.bincount(group[u], reference - loss, minlength=n) / (w @ np.bincount(group[u], minlength=n))
            rows.append(
                dict(
                    split=split,
                    model=key,
                    calls=len(calls),
                    unique=u.sum(),
                    shooter=correct.sum(),
                    timely=(correct & (first[calls] >= 32)).sum(),
                    top_pair_shooter=(u & (actual == top // 10)).sum(),
                    pair=exact.sum(),
                    precision=correct.mean(),
                    gain=diff.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    conditional_nll=loss.mean(),
                    loss_gain=(reference - loss).mean(),
                    loss_low=np.quantile(change, 0.025),
                    loss_high=np.quantile(change, 0.975),
                )
            )
        np.savez(OUT / f"gaplatent-{split}-local.npz", r=r[calls], **archive)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "gaplatent.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
