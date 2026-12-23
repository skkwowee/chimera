"""Online development replay corrections. Earlier completed rounds only.
Identity follows anonymous freeze slots. Use gear-adjusted gun damage and
round-average forecast errors with fixed shrinkage, never a fitted stack."""

import numpy as np
from columbiteform16 import rounds
from crocoiteagatepair16 import ROOT, development, g, sample
from crocoiteonyxprice16 import FILE as PRICE
from crocoiteonyxprice16 import ROUTE
from scipy.special import expit, logit

FILE = ROOT / "crocoiteagateform-local.npz"


def residuals(r, net, basis, tr, te):
    out = np.zeros_like(net)
    for train, test in zip(tr, te):
        x = basis[train].reshape(-1, basis.shape[-1])
        beta = np.linalg.solve(x.T @ x + 5 * np.eye(x.shape[1]), x.T @ net[train].ravel())
        out[test] = net[test] - basis[test] @ beta
    assert np.all(te.sum(0) == 1)
    return out


def running(d, r, inv, err, carry=False, reverse=False, lag=0):
    avg = np.bincount(inv, weights=err, minlength=len(r)) / np.bincount(inv, minlength=len(r)).clip(1)
    valid = np.bincount(inv, minlength=len(r)) > 0
    rd = d.iloc[r]["round"].to_numpy()
    block = np.where(rd <= 24, (rd - 1) // 12, 2 + (rd - 25) // 3)
    correction = np.zeros(len(r))
    for ids in d.iloc[r].groupby(["series", "demo"]).indices.values():
        ids = ids[rd[ids].argsort()]
        for j in ids:
            h = ids[(rd[ids] < rd[j] - lag) & valid[ids]]
            if not carry:
                h = h[block[h] == block[j]]
            sign = np.where((block[h] - block[j]) % 2, -1.0, 1.0) if reverse else 1.0
            correction[j] = (avg[h] * sign).sum() / (5 + len(h))
    return correction[inv]


def main():
    d = development()[0]
    z = sample()
    with np.load(ROUTE) as f, np.load(PRICE) as price:
        s = f["s"]
        np.testing.assert_array_equal(s, price["s"])
        r, inv, previous, net, basis = rounds(dict(r=z["r"][s]), d)
        live = f["live"]
        y = f["y"][:, 4]
        out = dict(s=s)
        order = np.roll(np.arange(10).reshape(2, 5), 1, axis=1).ravel()

        def contrast(x, mask=live):
            def side(k):
                sl = slice(k, k + 5)
                return (x[:, sl] * mask[:, sl]).sum(1) / mask[:, sl].sum(1)

            return side(0) - side(5)

        for split, (tr, te) in g.clocks(d, dict(r=r), z["r"]):
            key = split + "_"
            train, test = tr[:, -len(r) :], te[:, -len(r) :]
            np.testing.assert_array_equal(test[:, inv], te[:, s])
            for ids in d.iloc[r].groupby(["series", "demo"]).indices.values():
                assert np.all(test[:, ids] == test[:, ids[:1]])
            adj = residuals(r, net, basis, train, test)
            p = price[key + "base"]
            err = y - p
            form = previous(adj)
            hp = contrast(form)
            team = contrast(form, np.ones_like(live))
            reset = running(d, r, inv, err)
            side = running(d, r, inv, err, True)
            club = running(d, r, inv, err, True, True)
            pre = contrast(previous(adj, "lag"))
            residual = running(d, r, inv, err, True, lag=1)
            week = 0.25 * hp + side
            deltas = dict(
                base=hp * 0,
                hp=0.25 * hp,
                team=0.25 * team,
                peer=0.25 * contrast(form[:, order]),
                raw=0.25 * contrast(previous(net)),
                carry=0.25 * contrast(previous(adj, "carry")),
                side=side,
                reset=reset,
                club=club,
                blend=week,
                strong=2 * week,
                lag=0.25 * pre + residual,
                pooled=0.25 * team + side,
                personal=0.25 * (hp - team),
                wrong=0.25 * contrast(form[:, order]) + side,
            )
            for mode, v in deltas.items():
                out[key + mode] = expit(logit(p.clip(1e-8, 1 - 1e-8)) + v)
            np.testing.assert_allclose(out[key + "base"], p, atol=1e-7)
            first = d.iloc[r[inv]]["round"].to_numpy() == 1
            assert (week[first] == 0).all()
            print(split, len(r), len(s), np.std(hp), np.std(side))
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
