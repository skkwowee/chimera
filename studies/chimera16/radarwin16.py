"""Value every possible next casualty on the full preplant snapshot grid.

Development spectator models. Only training labels select a realized
branch. Held forecasts integrate the predicted first opposing fatality
within three seconds, leaving all other positions fixed. The plant
label can overlap that interval in either order. Also integrate the
within-20s plant label before scoring the round. Direct fits use exactly
the same covariates. No held realized event conditions any forecast.
"""

import numpy as np
import pandas as pd
from gapcascade16 import opening
from gapcornercheck16 import distribute
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def grid(d, h):
    r = np.flatnonzero(h[:, -1, :, 13].max(1) == 0)
    x = h[r, -1]
    alive = x[:, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :, 0] > 0
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1] > 0
    assert not (inv & ~alive).any() and not inv[:, 5:].any() and (inv.sum(1) <= 1).all()
    with np.load(OUT / "radargrid-local.npz") as z:
        np.testing.assert_array_equal(alive, z["live"][r])
        np.testing.assert_array_equal(z["lags"], [128, 96, 64, 32, 0])
        path = z["dist"][r, ..., 0]
    clock = d.seconds.to_numpy()[r, None]
    left = alive[:, None, :] & (np.arange(11)[None, :, None] != np.arange(1, 11)[None, None, :])
    t, ct = left.reshape(-1, 11, 2, 5).sum(3).transpose(2, 0, 1)
    delta = t - ct

    def side(k):
        val = left * x[:, None, :, k]
        return val[:, :, :5].sum(2) - val[:, :, 5:].sum(2)

    def stack(*args):
        return np.stack(np.broadcast_arrays(*args), axis=2).astype(float)

    state = stack(
        clock,
        (clock - 75).clip(min=0),
        (clock - 95).clip(min=0),
        t,
        ct,
        delta / (t + ct).clip(min=1),
        t == 1,
        ct == 1,
        t == 0,
        ct == 0,
        side(5),
        side(6),
        side(7),
    )
    carrier = left & inv[:, None, :]
    held = carrier.any(2)
    now = path[:, :, -1]
    prox = np.exp(-now / 850)[:, None] * left[:, :, None, :]
    a, b = prox[:, :, :, :5], prox[:, :, :, 5:]
    lead = a.max(3)
    block = b.max(3)
    attack = a.sum(3)
    guard = b.sum(3)
    focus = (prox * carrier[:, :, None, :]).sum(3)
    inside = (zone[:, None, :] & carrier).any(2)
    dist = (now * inv[:, None, :]).sum(2).min(1)[:, None] * held
    status = stack(held, inside, dist, focus.max(2))
    coord = stack(
        attack.max(2),
        attack.min(2),
        guard.max(2),
        guard.min(2),
        lead.max(2),
        (attack - guard).max(2),
        (lead - block).max(2),
        (focus * guard).sum(2),
        (focus * attack).sum(2),
        (focus * block).sum(2),
    )
    advance = ((path[:, :, 0] - now) / 440).clip(-1, 1)[:, None] * left[:, :, None]
    flow = stack(
        (advance * focus[:, :, :, None] * carrier[:, :, None, :]).sum((2, 3)),
        (advance[:, :, :, :5] * a).sum(3).max(2),
        (advance[:, :, :, 5:] * b).sum(3).max(2),
        (advance[:, :, :, :5] * focus[:, :, :, None]).sum((2, 3)),
        (advance[:, :, :, 5:] * focus[:, :, :, None]).sum((2, 3)),
    )
    form = dict(
        roster=state,
        route=np.concatenate([state, status, coord], axis=2),
        move=np.concatenate([state, status, coord, flow], axis=2),
    )
    assert all(np.isfinite(z).all() for z in form.values())
    return r, alive, form


def mass(split, r, live):
    with np.load(OUT / f"gapopener-{split}-local.npz") as z:
        rr = z["r"]
        pos = np.isin(rr, r)
        nr = np.searchsorted(r, rr[pos])
        np.testing.assert_array_equal(np.unique(nr), np.arange(len(r)))
        p = np.zeros((len(r), 11))
        # First column is a T killer, hence CT victim j.
        for side, victim in enumerate(("j", "i")):
            np.add.at(p, (nr, 1 + z[victim][pos]), z["first"][pos, side])
    p[:, 0] = 1 - p.sum(1)
    assert (p >= 0).all() and not p[:, 1:][~live].any()
    return distribute(p, live)


def fit(x, q, pl, y, tr, te):
    actual = x[np.flatnonzero(tr), q[tr]]
    keep = np.ptp(actual, axis=0) > 0
    sc = StandardScaler().fit(actual[:, keep])
    train = sc.transform(actual[:, keep])
    test = sc.transform(x[te][:, :, keep].reshape(-1, keep.sum()))

    def prob(target, branch=False):
        m = LogisticRegression(C=0.03, max_iter=100, solver="newton-cholesky")
        u = np.c_[train, 3 * pl[tr]] if branch else train
        m.fit(u, target[tr])
        assert m.n_iter_.max() < 100
        score = (test @ m.coef_[0, : test.shape[1]] + m.intercept_[0]).reshape(te.sum(), -1)
        if branch:
            return expit(score), expit(score + 3 * m.coef_[0, -1])
        return expit(score)

    p = prob(pl)
    win = prob(y)
    no, yes = prob(y, True)
    return np.stack([p, win, (1 - p) * no + p * yes], axis=2)


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, live, forms = grid(d, h)
    q = opening(h)[1][r] + 1
    assert np.c_[np.ones(len(r), bool), live][np.arange(len(r)), q].all()
    pl = np.load(OUT / "plantregion-local.npz")["delay"][r] <= 20
    y = d.win.to_numpy()[r]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        cases = mass(split, idx, live[use])
        table = {
            key + tag: np.full((len(r), size, 3), np.nan) for key in forms for tag, size in [("", 1), ("_next", 11)]
        }
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for k, x in forms.items():
                assert np.isnan(table[k][b]).all()
                table[k][b] = fit(x[:, :1], np.zeros_like(q), pl, y, a, b)
                table[k + "_next"][b] = fit(x, q, pl, y, a, b)
        assert all(np.array_equal(np.isfinite(z).all((1, 2)), use) for z in table.values())
        vals = {}
        for k, v in table.items():
            vals[k] = v[use, 0] if v.shape[1] == 1 else (v[use] * cases["actual"][:, :, None]).sum(1)
            if k == "move_next":
                for control, p in cases.items():
                    vals[control] = (v[use] * p[:, :, None]).sum(1)
        diff = setup(d, idx)
        preds = {}
        for j, task in enumerate(["plant", "win", "joint"]):
            target = pl[use] if j == 0 else y[use]
            loss = {k: (target - v[:, j]) ** 2 for k, v in vals.items()}
            for key, v in vals.items():
                p = v[:, j]
                preds[task + "_" + key] = p
                row = dict(
                    split=split,
                    task=task,
                    model=key,
                    n=len(idx),
                    rate=target.mean(),
                    forecast=p.mean(),
                    brier=loss[key].mean(),
                )
                for ref in ["roster", "route", "move", "roster_next", "move_next", "same_side", "neutral"]:
                    row.update({ref + "_" + a: b for a, b in diff(loss[ref] - loss[key]).items()})
                if j == 2:
                    row.update({"direct_" + a: b for a, b in diff((target - v[:, 1]) ** 2 - loss[key]).items()})
                rows.append(row)
        np.savez_compressed(OUT / f"radarwin-{split}-local.npz", r=idx, **preds)
        print(split, len(idx), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "radarwin.csv", index=False)
    print(out.query("split=='maps' and task=='win'").iloc[:, :12].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
