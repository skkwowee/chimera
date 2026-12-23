"""Calibrate each active combat branch before taking expectations.
Fit against realized paths, with past errors from direct predictions."""

import numpy as np
from crocoiteazuritebranch16 import FILE as BRANCH
from crocoiteazuritebranch16 import PRIOR, ROOT
from crocoiteazuritecal16 import FILE as CAL
from crocoiteazuritecal16 import (
    NEST,
    ROUTE,
    STREAM,
    development,
    g,
    models,
    residuals,
    rounds,
    running,
    sample,
)
from scipy.special import expit

FILE = ROOT / "crocoiteazuriteintegrate-local.npz"


def main():
    z = sample()
    d = development()[0]
    with (
        np.load(NEST) as a,
        np.load(ROUTE) as f,
        np.load(STREAM) as b,
        np.load(BRANCH) as price,
        np.load(PRIOR) as bank,
        np.load(CAL) as cal,
    ):
        s = f["s"]
        for obj in (a, b, price, bank, cal):
            np.testing.assert_array_equal(s, obj["s"])
        ids, inv, prev, net, basis = rounds(dict(r=z["r"][s]), d)
        tags = (
            np.random.default_rng(71).permutation(d.iloc[ids].series.nunique())[
                d.iloc[ids].groupby("series").ngroup().to_numpy()
            ]
            % 4
        )
        np.testing.assert_array_equal(tags[inv], a["tags"])
        live = f["live"]
        y = f["y"][:, 4]
        weight = 1 / np.bincount(inv)[inv]
        term = price["terminal"]
        actual = term[np.arange(len(s)), f["path"]]
        active = actual < 0
        print("terminal", np.sum(~active), np.sum(actual[~active] != y[~active]))

        def form(adj):
            hp = prev(adj) * live
            return hp[:, :5].sum(1) / live[:, :5].sum(1) - hp[:, 5:].sum(1) / live[:, 5:].sum(1)

        out = dict(s=s)
        for split, (tr, te) in g.clocks(d, dict(r=ids), z["r"]):
            key = split + "_"
            train, test = tr[:, -len(ids) :], te[:, -len(ids) :]
            hp = form(residuals(ids, net, basis, train, test))
            base = b[key + "feed"]
            error = running(d, ids, inv, y - base, True)
            past = a[key + "inner"]
            inner = price[key + "inner"].astype(float)
            logits = price[key + "logits"].astype(float)
            mass = bank[split]
            for j, mask in enumerate(train):
                held = np.arange(4)[:, None] == tags
                damage = form(residuals(ids, net, basis, mask & ~held, held))
                use = mask[inv] & active
                target = test[j, inv]
                # A direct nested forecast supplies earlier error for both models.
                residual = running(d, ids, inv, y - past[j], True)
                x = np.c_[np.ones(len(s)), inner[j], damage, residual]
                coefs = dict(models(x[use], y[use], weight[use]))
                coefs["transfer"] = cal[key + "coef_fit"][j]
                coefs["high"] = np.array([0, 1, 0.5, 2])
                for name, beta in coefs.items():
                    out.setdefault(key + "coef_" + name, np.zeros((len(train), 4)))[j] = beta
                    shift = beta[0] + hp[target] * beta[2] + error[target] * beta[3]
                    p = expit(logits[target] * beta[1] + shift[:, None])
                    pred = (np.where(term[target] >= 0, term[target], p) * mass[target]).sum(1)
                    out.setdefault(key + name, np.zeros(len(s)))[target] = pred
            print(split, out[key + "coef_fit"].mean(0))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
