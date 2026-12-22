"""Phosgenite. Price a potential second kill and the helper identities.

Fit all logistic models on the +2 s training sample. The common
current-state features and parameter penalty follow Aragonite.
Previous exactly reproduces its integration over four first-kill and
trade outcomes plus no kill. Stage adds a second kill by the initial
killer and distinguishes a subsequent trade. Identity also prices
material removed, material kept by the trader, and local threat.
The status controls keep the forecast distribution of the first pair
and the full set of four possible responses unchanged. Anonymous
replaces the two helpers' economic and spatial prices with the average
across living candidates. Rotated exchanges helper prices within that
same set. No realized casualty or later inventory prices a held game.
"""

import numpy as np
from aragonitefeatures16 import A, B
from aragonitescore16 import complete, design
from orpimentscore16 import gather
from phosgenitefire16 import FILE as FIRE
from phosgenitefire16 import FIRST, OUT, development, groups, layout, load
from rhodonitecue16 import degrees, expit, logistic

FILE = OUT / "phosgeniteprice-win-local.npz"


def read():
    raw, g = load()
    return {k: v[g["hold"]] for k, v in raw.items()}, g


def target(z):
    arm = z["src"] // 5
    code = 4 * arm + z["trade"].astype(int) + 2 * (z["second"] >= 0)
    return np.where(arm < 0, 8, code)


def pool(z):
    x = z["x"][:, 0]
    k = z["kit"]
    near = np.exp(-z["dist"][:, 0] / 600)
    cover = z["seen"][:, 0] * np.exp(-degrees(x) / 9)
    armed = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] == 0)
    active = cover * armed[:, :, None]
    values = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 7] / 4800,
            x[:, :, 6] / 100,
            k[:, :, 0],
            k[:, :, 10],
            near.max(1),
            active.max(1),
            active.max(2),
            k[:, :, 1],
            k[:, :, 2],
        ],
        -1,
    )
    orientation = np.where(np.arange(10) < 5, -1.0, 1.0)
    return values * orientation[None, :, None] * z["live"][:, :, None]


def actual(z, h):
    # Sign is change to T strength from removing a given player.
    def role(k):
        j = z[k]
        return h[np.arange(len(j)), j] * (j >= 0)[:, None]

    lost = role("dst") + role("second") + role("src") * z["trade"][:, None]
    return np.c_[lost, -role("back")]


def models(z, g, cv, first, book, features=None):
    n = len(z["r"])
    x = design(z) if features is None else features
    y = z["win"]
    code = target(z)
    # Keep original Aragonite ordering, victim team first.
    old_y = np.where(code == 8, 4, 2 * (1 - code // 4) + code % 2)
    old_law = complete(first.reshape(n, 2, 25, 2).sum(2)[:, ::-1])
    h = pool(z)
    roles = actual(z, h)
    u, e, c = layout(g)
    a, b = A[e], B[e]
    valid = z["live"][u[:, None], c]
    available = valid.sum(1, keepdims=True).clip(min=1)
    prior = first.sum(2)
    mass = prior[u, e]
    residual = 1 - prior.sum(1)
    clock = book["clock_edge"]
    arm = (a // 5) * 4
    weights = {k: complete(v[:, 20:]) for k, v in book.items() if "_" not in k}
    # Compact indicator for which team lost the first player and
    # whether a trade or double removes another player.
    one = 3 * np.eye(9)[:, :8]
    out = {}

    def add(key, idx, q):
        out.setdefault(key, np.zeros(n))[idx] = q

    for tr, te in zip(*cv, strict=True):
        m = x[tr].mean(0)
        sd = x[tr].std(0).clip(0.04)
        X = np.c_[np.ones(n), ((x - m) / sd).clip(-4, 4)]
        w = X.shape[1]

        def evaluate(obs, future, train=tr, test=te, X=X, w=w):
            beta = logistic(np.c_[X[train], obs[train]], y[train], penalty=125)
            return expit((X[test] @ beta[:w])[:, None] + future @ beta[w:])

        old = 3 * np.eye(5)[:, :4]
        p = evaluate(old[old_y], old)
        add("previous", te, (p * old_law[te]).sum(1))
        p = evaluate(one[code], one)
        for name, laws in weights.items():
            add("stage_" + name, te, (p * laws[te]).sum(1))
        # Price material and trade cover with the same slopes across all helpers.
        beta = logistic(np.c_[X[tr], one[code[tr]], roles[tr]], y[tr], penalty=125)
        bx = beta[:w]
        shift = one @ beta[w : w + 8]
        remove, save = np.split(beta[w + 8 :], 2)
        ix = np.flatnonzero(te[u])
        r = u[ix]
        tm = c[ix]
        val = valid[ix]
        grid = h[r[:, None], tm]
        rm = grid @ remove
        keep = grid @ (-save)
        first_loss = h[r, b[ix]] @ remove
        other_loss = h[r, a[ix]] @ remove
        base = X @ bx
        no = expit(base) * residual
        label = np.arange(5) < 4
        scenario = arm[ix, None, None] + label[:, None] + 2 * label
        plus = (
            base[r, None, None]
            + first_loss[:, None, None]
            + other_loss[:, None, None] * label[:, None]
            + shift[scenario]
        )
        scope = np.arange(4)
        nxt = np.broadcast_to(scope, val.shape)
        for step in (3, 2, 1):
            j = (scope + step) % 4
            nxt = np.where(val & val[:, j], j, nxt)

        def mean(v, val=val, ix=ix):
            return np.broadcast_to((v * val).sum(1, keepdims=True) / available[ix], v.shape)

        key = np.arange(len(ix))[:, None]
        for name, lo, hi in [
            ("identity", rm, keep),
            ("anonymous", mean(rm), mean(keep)),
            ("rotated", rm[key, nxt], keep[key, nxt]),
            ("no_actor", rm, mean(keep)),
        ]:
            p = expit(plus + np.pad(lo, ((0, 0), (0, 1)))[:, None, :] + np.pad(hi, ((0, 0), (0, 1)))[:, :, None])
            gain = (p * clock[ix]).sum((1, 2)) * mass[ix]
            add(name, te, (no + np.bincount(r, gain, minlength=n))[te])
    out["blend"] = (out["identity"] + out["previous"]) / 2
    assert all(np.isfinite(v).all() and v.min() > 0 and v.max() < 1 for v in out.values())
    return out


def main():
    d = development()[0]
    z, g = read()
    save = {k: z[k] for k in ("r", "tick")}
    for s, cv in groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])):
        f = gather(FIRST, z, s)
        p = gather(FIRE, z, s)
        result = models(z, g, cv, f["direct_edges"], p)
        save.update({s + "_" + k: v for k, v in result.items()})
        print(s, {k: round(((v - z["win"]) ** 2).mean(), 8) for k, v in result.items()}, flush=True)
    with np.load(OUT / "aragonitescore-review-local.npz") as f:
        np.testing.assert_allclose(save["strict_previous"], f["win"], atol=1.0e-7)
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
