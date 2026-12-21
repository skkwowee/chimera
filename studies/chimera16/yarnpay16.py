"""Price the next gunfight together with control of the bombsite.

Every model sees the same development-only preplant snapshot. Use the
29 fight outcomes including whether the opener survives, the seven
site outcomes at five seconds, or both. Train against realized conditions
on the training series, then evaluate all 203 alternatives for each held
pause. End without a plant fixes the winner. A plant permits either
winner. No playing-state label or actual future fight is used as an input
at deployment. A separate restricted comparison evaluates conditional
forecasts with hindsight. The cross frequency table is fitted solely on
the outer training series and shrunk toward independence.
"""

import numpy as np
from history16 import OUT, development
from keelearly16 import CASES, normalize, solve
from northearly16 import CASE, EARLY, branches
from oaknet16 import SPLITS, read
from scipy.special import expit


def path(s):
    return OUT / f"yarnpay-{s}-local.npz"


def factors(z):
    b = branches()
    dead = CASES[CASE].astype(float)
    alive = z["live"].reshape(-1, 2, 5).sum(2)
    low = alive[:, None, :] - dead
    fight = np.concatenate(
        [np.broadcast_to(b, (len(low), *b.shape)), 2 * (low == 0), low == 1, 2 * dead / alive[:, None, :]], -1
    ).astype("f")
    left = z["left"]
    close = np.exp(-left / 20)
    site = np.concatenate(
        [
            np.broadcast_to(np.eye(7) * 2, (len(low), 7, 7)),
            3 * np.eye(7)[None] * close[:, None, None],
            1.5 * np.eye(7)[None] * (alive.min(1) <= 2)[:, None, None],
        ],
        -1,
    ).astype("f")
    # Share interactions across branches with similar manpower changes.
    signed = dead[:, 1] - dead[:, 0]
    support = np.c_[np.arange(7) == 1, np.isin(np.arange(7), [2, 3]), np.arange(7) == 3, np.arange(7) == 4]
    interaction = np.c_[signed, dead.sum(1), EARLY, CASE == 4][:, None, :, None] * support[None, :, None, :]
    return fight, site, interaction.reshape(29, 7, -1).astype("f")


def estimate(z, frame, base, s):
    f, h, cross = factors(z)
    y = z["target"] % 2
    j, k = z["code"], z["site"]
    n = len(j)
    tr, te = z[s + "_train"], z[s + "_test"]
    active = te.any(0)
    np.testing.assert_array_equal(te.sum(0), active)
    m = active.sum()
    value = dict(direct=np.zeros(m), fight=np.zeros((m, 29)), site=np.zeros((m, 7)), joint=np.zeros((m, 29, 7)))
    ratios = np.zeros((len(tr), 29, 7))
    fold = np.full(m, -1)
    for l, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(frame.series[a]) & set(frame.series[b])
        x = normalize(base, a) * 0.48
        use = np.flatnonzero(a & z["known"])
        held = b[active]
        fold[held] = l
        empirical = np.bincount(j[use] * 7 + k[use], minlength=203).reshape(29, 7)
        expected = np.outer(empirical.sum(1), empirical.sum(0)) / len(use)
        ratios[l] = ((empirical + 15) / (expected + 15)).clip(0.025, 40)

        def model(name, one, two, use=use, x=x, b=b, held=held):
            r = use[k[use] < 5] if two else use
            feat = [x[r]]
            if one:
                feat.append(f[r, j[r]])
            if two:
                feat.append(h[r, k[r]])
            if one and two:
                feat.append(cross[j[r], k[r]])
            v = solve(np.column_stack(feat), y[r], np.ones(len(r)), 32)
            at = x.shape[1]
            p = (x[b] @ v[:at] + v[-1])[:, None, None]
            if one:
                p = p + (f[b] @ v[at : at + f.shape[2]])[:, :, None]
                at += f.shape[2]
            if two:
                p = p + (h[b] @ v[at : at + h.shape[2]])[:, None, :]
                at += h.shape[2]
            if one and two:
                p = p + cross @ v[at:-1]
            score = expit(p)
            if two:
                score[:, :, 5:] = [0.0, 1.0]
            value[name][held] = score.reshape(value[name][held].shape)

        model("direct", False, False)
        model("fight", True, False)
        model("site", False, True)
        model("joint", True, True)
        if l % 15 == 0:
            print(s, l, flush=True)
    assert (fold >= 0).all() and n == len(base)
    np.savez(path(s), r=z["r"][active], fold=fold, ratios=ratios, **value)


def main():
    z = read()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        base = np.c_[f["base"], z["context"]]
    for s in SPLITS:
        estimate(z, frame, base, s)


if __name__ == "__main__":
    main()
