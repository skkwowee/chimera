"""Riebeckite. Who fires within the next eight ticks?

Quarter-second readings. Train on a seeded one-in-sixteen sample
of eligible actor rows per fold and score every held actor. Fit one ridge logistic model on live
actors, pooling both teams. Dead slots receive zero. No minimum
round length. An emission is any recorded firearm shot. No claim
of a particular target, intent or hearing. Development only.
"""

import numpy as np
import pandas as pd
from crocidolitefinish16 import OUT, extras, window
from ferberiteprice16 import standard
from lepidocrocitescore16 import assess_one
from riebeckiteready16 import CACHE, bank, columns, development, groups, loadkit, local, read
from sklearn.linear_model import LogisticRegression

FILE = CACHE / "riebeckitetime-fire-local.npz"


def gun(z, m):
    r = z["r"][m]
    t = z["tick"][m]
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], r, t, 8)
    ok = (e[:, 2] >= 0) & (e[:, 4] == 1) & (e[:, 5] == 2)
    lag = e[ok, 1] - t[a[ok]]
    assert (lag > 0).all() and (lag <= 8).all()
    out = np.full((len(r), 10), 999)
    np.minimum.at(out, (a[ok], e[ok, 2]), lag)
    return out[np.arange(len(r))[:, None], local(z)[m]]


def context(z, b, m):
    v = b["base"][m]
    pulse = extras(z, b)[0]

    def both(x, y):
        return np.concatenate([x, y.transpose(0, 2, 1, 3)], 1)

    own = both(v[..., 6:32], v[..., 32:58])
    danger = both(v[..., 32:58], v[..., 6:32])
    occ = both(b["cue"][m, :, :, :6], b["cue"][m, :, :, 6:])
    p = own.max(2)
    q = danger[:, :, :, [11, 12, 13, 19, 21, 23, 24, 25]].max(2)
    tag = (local(z)[m] == z["killer"][m, None])[:, :, None]
    return np.concatenate([p, q, occ.max(2), tag, *[h[m] for h in pulse.values()]], 2)


def main():
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    fr = d.iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m], frame=fr)
    lag = gun(z, m)
    y = (lag < 999).astype(float)
    slots = local(z)[m]
    valid = z["state"][m][np.arange(len(fr))[:, None], slots, 5] > 0
    assert not y[~valid].any()
    kit = loadkit(z)
    x = context(z, bank(z), m)
    i, j = np.where(valid)
    shared = x[i, j]
    extra = {k: columns(z, kit, k)[m][i, slots[i, j]] for k in ("kit", "timing", "family", "stale", "peer", "load")}
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    out = []
    for s, (tr, te) in groups(d, here):
        p = {}
        for k in ("base", "kit", "peer"):
            if s != "strict" and k == "peer":
                continue
            v = shared if k == "base" else np.c_[shared, extra[k]]
            q = np.zeros_like(y)
            for a, h in zip(tr, te, strict=True):
                train = a[i]
                test = h[i]
                assert not (train & test).any()
                pick = np.random.default_rng(16).permutation(np.flatnonzero(train))[::16]
                used = np.r_[pick, np.flatnonzero(test)]
                u = standard(v[used].astype(float), np.arange(len(pick)))[:, 1:]
                reg = LogisticRegression(C=0.1, max_iter=130, tol=1e-6)
                reg.fit(u[: len(pick)], y[i[pick], j[pick]])
                q[i[test], j[test]] = reg.predict_proba(u[len(pick) :])[:, 1]
            assert (q[valid] > 0).all()
            p[k] = q
            save[s + "_" + k] = q
        ok = np.ones(len(fr), bool)
        focus = slots == z["killer"][m, None]
        for tag, mask in (("all", valid), ("killer", focus), ("other", valid & ~focus)):
            assess_one(out, here, fr, s, ok, tag, "fire", y * mask, {k: v * mask for k, v in p.items()}, "kit")
        print(s, len(i), y.sum(), {k: round(float(((v - y) ** 2).sum(1).mean()), 7) for k, v in p.items()}, flush=True)
    pd.DataFrame(out).to_csv(OUT / "riebeckitetime.csv", index=False, float_format="%.9f")
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
