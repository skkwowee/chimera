"""Transfer fold-specific regularized calibration from a nested direct
forecast to the frozen +32 combat model. Fit damage baselines inside
each inner fold too. Every training history is from the same demo."""

import numpy as np
from crocoiteagateform16 import residuals, rounds, running
from crocoiteagatestream16 import FILE as STREAM
from crocoiteazuritenest16 import FILE as NEST
from crocoiteazuritenest16 import ROOT, ROUTE, development, g, sample
from scipy.special import expit, logit

FILE = ROOT / "crocoiteazuritecal-local.npz"


def calibrate(x, y, wt, prior, penalty):
    beta = prior.copy()
    reg = np.diag(penalty)
    for _ in range(15):
        p = expit(x @ beta)
        grad = x.T @ (wt * (p - y)) + reg @ (beta - prior)
        h = x.T @ ((wt * p * (1 - p))[:, None] * x) + reg
        beta -= np.linalg.solve(h, grad)
        if np.abs(grad).max() < 1e-7:
            break
    assert np.abs(grad).max() < 1e-5
    return beta


def models(x, y, w):
    beta = np.array([0.0, 1.0, 0.25, 1.0])
    penalty = np.array([50.0, 50.0, 4.0, 0.25])
    yield "fixed", beta
    for name, p, reg in (
        ("fit", beta, penalty),
        ("weak", beta, 0.1 * penalty),
        ("tight", beta, 10 * penalty),
        ("neutral", np.array([0.0, 1.0, 0.0, 0.0]), penalty),
        ("scale", beta, np.array([50.0, 50.0, 1e8, 1e8])),
        ("history", beta, np.array([1e8, 1e8, 4.0, 0.25])),
    ):
        yield name, calibrate(x, y, w, p, reg)


def main(seed=71, folds=4, output=FILE, nested=NEST):
    z = sample()
    d = development()[0]
    with np.load(nested) as a, np.load(ROUTE) as f, np.load(STREAM) as b:
        s = f["s"]
        for obj in (a, b):
            np.testing.assert_array_equal(s, obj["s"])
        ids, inv, prev, net, basis = rounds(dict(r=z["r"][s]), d)
        tags = (
            np.random.default_rng(seed).permutation(d.iloc[ids].series.nunique())[
                d.iloc[ids].groupby("series").ngroup().to_numpy()
            ]
            % folds
        )
        np.testing.assert_array_equal(tags[inv], a["tags"])
        live = f["live"]
        y = f["y"][:, 4]
        w = 1 / np.bincount(inv)[inv]
        out = dict(s=s)

        def matrix(p, adj):
            hp = prev(adj) * live
            delta = hp[:, :5].sum(1) / live[:, :5].sum(1) - hp[:, 5:].sum(1) / live[:, 5:].sum(1)
            e = running(d, ids, inv, y - p, True)
            return np.c_[np.ones(len(p)), logit(p.clip(1e-7, 1 - 1e-7)), delta, e]

        for split, (tr, te) in g.clocks(d, dict(r=ids), z["r"]):
            key = split + "_"
            train, test = tr[:, -len(ids) :], te[:, -len(ids) :]
            adj = residuals(ids, net, basis, train, test)
            outer = dict(direct=matrix(a[key + "direct"].astype(float), adj), path=matrix(b[key + "feed"], adj))
            np.testing.assert_allclose(expit(outer["path"] @ np.array([0, 1, 0.25, 1])), b[key + "online"], atol=2e-7)
            inner = a[key + "inner"].astype(float)
            np.testing.assert_array_equal(inner > 0, train[:, inv])
            np.testing.assert_array_equal(test[:, inv], te[:, s])
            for j, mask in enumerate(train):
                held = np.arange(folds)[:, None] == tags
                inside = mask & ~held
                assert not np.any(inside & test[j])
                hp = residuals(ids, net, basis, inside, held)
                use = mask[inv]
                target = test[j, inv]
                x = matrix(inner[j], hp)
                for name, beta in models(x[use], y[use], w[use]):
                    out.setdefault(key + "coef_" + name, np.zeros((len(train), 4)))[j] = beta
                    for kind, values in outer.items():
                        out.setdefault(key + kind + name, np.zeros(len(s)))[target] = expit(values[target] @ beta)
            print(split, out[key + "coef_fit"].mean(0), flush=True)
    np.savez(output, **out)


if __name__ == "__main__":
    main()
