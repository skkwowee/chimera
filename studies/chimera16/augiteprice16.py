"""Augite. Estimate round value when a finisher falls later.

Expand the six injury states on each side to nine. For each
state with gun deaths, add a version where at least one of the
opposing finishers dies after the original deadline yet within
their own reply window. Cap the flag at one. A single finisher
can kill more than one opponent. Its death must not be counted
once per kill. Any uses a separate flag for a finisher dying at
any time in the reply window and keeps the original count basis.
Late uses only post-deadline flags. Count also updates the
advantage by one per affected side in that branch.

Price the 81 outcomes with the same sampled training reading per
kill as Akaganeite. Keep every held prediction independent of the
realized path. Reconstruct the old 36 prices as a check. Save two
training-only rates for comparing against constant allocations.
Development only.
"""

import time

import numpy as np
import pandas as pd
from aegirineprice16 import OUT, SAVE, development, injury, label, read
from akaganeiteprice16 import DROP, branches
from augitereply16 import CACHE, collect, truth
from ferberiteprice16 import choose_rows, counts, design, expit, forces, groups, logistic, standard

FILE = CACHE / "augiteprice-rates-local.npz"
SIMPLE = np.array([0, 1, 2, 3, 4, 5, 3, 4, 5])
L, R = np.indices((9, 9)).reshape(2, -1)
BASE = SIMPLE[L] * 6 + SIMPLE[R]
FLAG = np.c_[L >= 6, R >= 6]
METHODS = ("any", "late", "count")


def realized(q, idx, anytime=False):
    cost = q[:, :, 11:20:2] if anytime else q[:, :, 31:]
    lost = cost.reshape(len(q), 2, -1).sum(2) > 0
    state = np.c_[idx // 6, idx % 6] + 3 * lost
    use = state[:, 0] * 9 + state[:, 1]
    np.testing.assert_array_equal(BASE[use], idx)
    np.testing.assert_array_equal(FLAG[use], lost)
    return use


def extra(z, kind):
    _, ours, foes = forces(z)
    a = ours - DROP[SIMPLE[R]]
    b = foes - DROP[SIMPLE[L]]
    flags = np.broadcast_to(3.5 * FLAG, (len(ours), 81, 2))
    if kind != "count":
        return flags
    before = counts(a.clip(0), b.clip(0))
    after = counts((a - FLAG[:, 0]).clip(0), (b - FLAG[:, 1]).clip(0))
    return np.concatenate([flags, 3 * (after - before)], 2)


def fit(y, x, basis, add, idx, sel, cv, m):
    ref = basis[np.arange(len(y)), BASE[idx]]
    if add is not None:
        ref = np.c_[ref, add[np.arange(len(y)), idx]]
    out = np.zeros((m.sum(), 81))
    pos = m.cumsum() - 1
    for train, test in zip(*cv, strict=True):
        a = np.flatnonzero(train & sel)
        b = np.flatnonzero(test & m)
        assert not (train & test).any()
        g = standard(x[np.r_[a, b]], np.arange(len(a)))
        co = logistic(np.c_[g[: len(a)], ref[a]], y[a], penalty=100)
        k = g.shape[1]
        h = k + basis.shape[2]
        pred = (g[len(a) :] @ co[:k])[:, None] + (basis[b] @ co[k:h])[:, BASE]
        if add is not None:
            pred += add[b] @ co[h:]
        out[pos[b]] = expit(pred)
    assert (out > 0).all() and (out < 1).all()
    return out


def main():
    start = time.monotonic()
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    frame = d.iloc[z["r"]].reset_index(drop=True)
    y, t, _ = injury(z)
    idx, _, _, _ = label(z, y, t)
    q = collect(truth(z))
    cost = q[:, :, 31:].sum((1, 2))
    falls = q[:, :, 11:20:2].sum((1, 2))
    deaths = q[:, :, 10:20].sum((1, 2))
    base = branches(z, True)
    x = design(z, d)[0]
    sel = choose_rows(z)
    splits = dict(groups(d, dict(r=z["r"], frame=frame)))
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    rows = []
    results = {"deaths": deaths, "all_falls": falls, "later": cost}
    for name, mask in (("training_pool", sel), ("quarter", m)):
        rows.append(dict(split=name, method="observed", n=mask.sum(), **{k: v[mask].sum() for k, v in results.items()}))
    with np.load(SAVE) as f:
        for k, v in save.items():
            np.testing.assert_array_equal(f[k], v)
        for s, (tr, te) in splits.items():
            rate = np.zeros((m.sum(), 2))
            for a, b in zip(tr, te, strict=True):
                take = a & sel
                rate[b[m]] = cost[take].sum() / np.array([deaths[take].sum(), falls[take].sum()])
            save[s + "_fraction"] = rate
            save[s + "_base"] = f[s + "_base_rates"][:, BASE]
    for key in ("base",) + METHODS:
        add = None if key == "base" else extra(z, key)
        use = realized(q, idx, key == "any")
        for s, cv in splits.items():
            pred = fit(z["win"], x, base, add, use, sel, cv, m)
            if key == "base":
                np.testing.assert_allclose(save[s + "_base"], pred, atol=1e-7)
                continue
            save[s + "_" + key] = pred
            # A single opposing gun death in an otherwise clean branch.
            delta = pred[:, 6 * 9] - pred[:, 3 * 9]
            rows.append(
                dict(
                    split=s,
                    method=key,
                    n=len(pred),
                    delta=delta.mean(),
                    p10=np.quantile(delta, 0.1),
                    p90=np.quantile(delta, 0.9),
                )
            )
        print(key, round(time.monotonic() - start, 2), flush=True)
        del add
    pd.DataFrame(rows).to_csv(OUT / "augiteprice.csv", index=False, float_format="%.9f")
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
