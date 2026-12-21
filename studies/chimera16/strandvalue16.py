"""Does the identity of losses carry value beyond five-second team counts?

Use all regular clocks in each development split. First obtain the
held forecast of casualty counts from gun paths plus residuals, or
postplant continuation. Assign identities within each count combination
using the linked player model. Compare the resulting payoff against
count-only, the original direct model and relabeling losses among living
teammates. No test outcomes enter a branch prediction.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from gapfresh16 import rotate
from gaplift16 import references
from history16 import OUT, development, load_forecasts
from order16 import weights
from pressmatch16 import compare
from scipy.special import expit, logit
from strandcount16 import COLLAPSE, C, T, branch_fields, counts, data, model
from strandfit16 import SPLITS, bank
from strandgrid16 import grid, targets
from strandmerge16 import calibrate
from volleyfirst16 import folds
from weavefit16 import distribution
from weavegrid16 import CELL, SETS


def path(split):
    return OUT / f"strandvalue-{split}-local.npz"


def mass(z, use, split):
    pre = z["pre"]
    mask = use[pre]
    with np.load(OUT / f"volleyjoint-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], np.flatnonzero(pre & use))
        for k, field in [("mass", "full"), ("replay", "reuse")]:
            vec = f[field] @ COLLAPSE
            z[k][:] = 0
            z[k][mask] = vec / vec.sum(1, keepdims=True)


def actors(g):
    role = g["state"]
    # HP, armor, gear, carrier, loaded, defuser action, C4 and site proximity.
    fields = role[:, :, [1, 4, 3, 5, 6, 19, 17, 18]].astype(float)
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)
    return fields * sign[None, :, None] * g["live"][:, :, None]


def surface(z, identity, loss, a, b, pre, extra):
    x = z["line"] if pre else z["rich"]
    c = z["count"]
    y = z["win"]
    actual = z["loss"]
    label = branch_fields(c[a], actual[a, 0], actual[a, 1])
    train = np.c_[x[a], label]
    if extra:
        train = np.c_[train, np.einsum("njk,nj->nk", identity[a], loss[a])]
    fit = fitlog(train, y[a])
    width = x.shape[1]
    cut = width + label.shape[1]
    beta = fit.coef_[0]
    linear = x[b] @ beta[:width] + fit.intercept_[0]
    add = branch_fields(c[b, None, None], T, C) @ beta[width:cut]
    logits = linear[:, None] + add.reshape(-1, 36)
    if not extra:
        return expit(logits)
    return logits, identity[b] @ beta[cut:]


def fit(split):
    d, z = data()
    n = len(load_forecasts()[0])
    g = grid()
    f = bank(split)
    use, groups = folds(d, np.arange(len(d)), n, split)
    np.testing.assert_array_equal(use, f["use"])
    mass(z, use, split)
    fn = model(z)
    v = actors(g)
    loss = targets() > 0
    names = ["direct", "count", "linked", "shift", "raw", "independent"]
    out = {k: np.zeros(len(d)) for k in names}
    held = np.zeros((len(d), 36))
    for m, (tr, te) in enumerate(groups):
        held[te] = counts(z, fn, tr, te)["extended"].reshape(-1, 36)
        for pre in [True, False]:
            select = z["pre"] == pre
            a, b = tr & select, te & select
            if not b.any():
                continue
            x = z["line"] if pre else z["rich"]
            out["direct"][b] = fitlog(x[a], z["win"][a]).predict_proba(x[b])[:, 1]
            value = surface(z, v, loss, a, b, pre, False)
            out["count"][b] = (held[b] * value).sum(1)
            logits, price = surface(z, v, loss, a, b, pre, True)
            ix = np.flatnonzero(b)
            for start in range(0, len(ix), 384):
                s = slice(start, start + 384)
                u = ix[s]
                live = g["live"][u]
                raw = distribution(f["joint"][u], f["terms"][u], live)
                ind = distribution(f["plain"][u], None, live)
                q = calibrate(raw, held[u])
                plain = calibrate(ind, held[u])
                offsets = price[s]
                wrong = offsets[np.arange(len(u))[:, None], rotate(live)]
                prob = expit(logits[s][:, CELL] + offsets @ SETS.T)
                alt = expit(logits[s][:, CELL] + wrong @ SETS.T)
                for key, p in [("linked", q), ("raw", raw), ("independent", plain)]:
                    out[key][u] = (prob * p).sum(1)
                out["shift"][u] = (alt * q).sum(1)
        if m % 10 == 0:
            print(split, m, len(groups), flush=True)
    if split == "strict":
        with np.load(OUT / "strandcount-local.npz") as t:
            np.testing.assert_allclose(held, t["extended"].reshape(-1, 36), atol=1e-7)
            np.testing.assert_allclose(out["count"], t["win_extended"], atol=1e-7)
    for k, p in out.items():
        assert np.all((p[use] > 0) & (p[use] < 1))
        print(split, k, np.average((p[use] - z["win"][use]) ** 2, weights=weights(d.iloc[use])), flush=True)
    np.savez(path(split), use=use, held=held, **out)


def score():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            u = f["use"]
            out = {k: f[k][u] for k in f.files if k not in ("use", "held")}
        frame = d.iloc[u]
        w = weights(frame)
        y = frame.win.to_numpy()

        def add(ref, name, p, q, split=split, w=w, y=y, frame=frame):
            rows.append(dict(split=split, ref=ref, model=name, **compare(frame, y, p, q, w)))

        for ref, name in [
            ("direct", "count"),
            ("direct", "linked"),
            ("count", "linked"),
            ("shift", "linked"),
            ("independent", "linked"),
            ("raw", "linked"),
        ]:
            add(ref, name, out[ref], out[name])
        if split in ["maps", "teams"]:
            for ref, p in references(split, y, w).items():
                for name in ["count", "linked"]:
                    q = p.copy()
                    m = (p > 0) & (p < 1)
                    q[m] = expit(logit(p[m]) + 0.5 * (logit(out[name][m]) - logit(out["direct"][m])))
                    add(ref, "update_" + name, p, q)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "strandvalue.csv", index=False)
    print(
        df.query("split=='strict' or ref in ['retained','candidate']")[
            ["split", "ref", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    opts = p.parse_args()
    if opts.split:
        fit(opts.split)
        return
    if not opts.score:
        for k in SPLITS:
            fit(k)
    score()


if __name__ == "__main__":
    main()
