"""Sequentially reproduce the frozen correction, then add past survival
surprises. Compute every prediction before updating the current round."""

import numpy as np
from crocoiteagateform16 import FILE as FORM
from crocoiteagateform16 import ROOT, ROUTE, development, g, residuals, rounds, sample
from crocoitecoralprice16 import FILE as EARLY
from crocoitejaspersurvive16 import MASK, PRIOR
from reefgrid16 import read as roster
from scipy.special import expit, logit

FILE = ROOT / "crocoiteagatestream-local.npz"


def replay(d, r, inv, ids, adj, live, y, p, risk, dead, tick):
    rd = d.iloc[r]["round"].to_numpy()
    result = np.zeros((len(inv), 8))
    slots = np.roll(np.arange(10).reshape(2, 5), 1, axis=1).ravel()
    rows = [np.flatnonzero(inv == i) for i in range(len(r))]
    for group in d.iloc[r].groupby(["series", "demo"]).indices.values():
        err = total = first_error = 0
        for h in group[rd[group].argsort()]:
            if rd[h] in (1, 13) or (rd[h] >= 25 and (rd[h] - 25) % 3 == 0):
                form = np.zeros((10, 2))
                n = 0
            ix = rows[h]
            people = ids[h]
            history = form[people] / (5 + n)
            if len(ix):

                def diff(value, weight=live[ix]):
                    a = weight[:, :5]
                    b = weight[:, 5:]
                    return (value[:5] * a).sum(1) / a.sum(1) - (value[5:] * b).sum(1) / b.sum(1)

                hp, excess = history.T
                result[ix] = np.column_stack(
                    [
                        diff(hp),
                        np.full(len(ix), err / (5 + total)),
                        diff(excess),
                        diff(excess[slots]),
                        diff(hp, live[ix] * (1 - risk[ix] + 0.05)),
                        diff(hp, live[ix] * (risk[ix] + 0.05)),
                        np.full(len(ix), first_error / (5 + total)),
                        np.full(len(ix), n),
                    ]
                )
                # Only behind this line is the round allowed into memory.
                assert np.all(y[ix] == y[ix[0]])
                err += y[ix[0]] - p[ix].mean()
                first_error += y[ix[0]] - p[ix[tick[ix].argmin()]]
                total += 1
                form[people, 1] += (risk[ix] - dead[ix]).sum(0) / live[ix].sum(0).clip(1)
            form[people, 0] += adj[h]
            n += 1
    return result.T


def main():
    d = development()[0]
    z = sample()
    with np.load(FORM) as b, np.load(ROUTE) as f, np.load(PRIOR) as prior, np.load(MASK) as m, np.load(EARLY) as early:
        s = f["s"]
        for a in (b, prior, m, early):
            np.testing.assert_array_equal(s, a["s"])
        r, inv, _, net, basis = rounds(dict(r=z["r"][s]), d)
        ids = roster()[r]
        y = f["y"][:, 4]
        live = f["live"]
        dead = m["y"][:, :, 0]
        out = dict(s=s)
        for split, (tr, te) in g.clocks(d, dict(r=r), z["r"]):
            key = split + "_"
            adj = residuals(r, net, basis, tr[:, -len(r) :], te[:, -len(r) :])
            risk = prior[split + "_risk"]
            assert not tr[te].any()
            h, e, v, wrong, remain, fight, opening, n = replay(
                d, r, inv, ids, adj, live, y, b[key + "base"], risk, dead, z["t"][s]
            )
            base = logit(b[key + "base"])
            blend = base + 0.25 * h + e
            np.testing.assert_allclose(expit(blend), b[key + "blend"], atol=1e-7)
            np.testing.assert_allclose(expit(base + 0.5 * h + 2 * e), b[key + "strong"], atol=1e-7)
            feed = early[key + "sortless"]
            e2 = replay(d, r, inv, ids, adj, live, y, feed, risk, dead, z["t"][s])[1]
            feedlog = logit(feed.clip(1e-8, 1 - 1e-8))
            models = dict(
                base=base,
                blend=blend,
                strong=base + 0.5 * h + 2 * e,
                excess=blend + 0.5 * v,
                peer=blend + 0.5 * wrong,
                remain=base + 0.25 * remain + e,
                fight=base + 0.25 * fight + e,
                opening=base + 0.25 * h + opening,
                feed=feedlog,
                online=feedlog + 0.25 * h + e2,
                high=feedlog + 0.5 * h + 2 * e2,
            )
            out["n"] = n
            for k, value in models.items():
                out[key + k] = expit(value)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
