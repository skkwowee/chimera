"""Regular clocks, no injury selection. Shared logit and pairwise loss model.

Fit by conditional pseudolikelihood as in weavefit16. Interactions are
symmetric. Training-only design columns sum links to other deaths. At
test time exact normalization averages over all loss vectors instead.
Run --split separately or omit arguments for a full rebuild.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from ripplepath16 import SPLITS
from strandgrid16 import grid, targets
from volleyfirst16 import folds
from weavefit16 import distribution, losses
from weavegrid16 import BITS, SETS, U, V


def path(split):
    return OUT / f"strandfit-{split}-local.npz"


def bank(split):
    with np.load(path(split)) as f:
        return dict(f)


def features(g):
    return np.concatenate([g[k] for k in ["state", "signals", "aim", "paths"]], 2)


def condition(edge, y):
    # Each pair occurs just once. The same feature coefficient contributes
    # to each conditional logit when the opposite slot has died.
    c = np.zeros((*y.shape, edge.shape[2]), dtype="f")
    for k, (i, j) in enumerate(zip(U, V, strict=True)):
        c[:, i] += edge[:, k] * y[:, j, None]
        c[:, j] += edge[:, k] * y[:, i, None]
    return c


def fit(split, d, n, g):
    r = np.arange(len(d))
    live = g["live"]
    label = targets() > 0
    use, groups = folds(d, r, n, split)
    node = features(g)
    row, slot = np.where(live)
    x = node[row, slot].astype(float)
    # Precompute separately within each snapshot. Only training rows of
    # this matrix are indexed. Test features use x and edge, never cond.
    cond = condition(g["edge"], label)[live]
    y = label[live]
    seen = np.zeros(len(r), bool)
    plain = np.zeros(live.shape)
    joint = plain.copy()
    terms = np.zeros((len(d), 45))
    coef = []
    for m, (a, b) in enumerate(groups):
        assert not (seen & b).any() and not (a & b).any()
        seen[b] = True
        tr, te = a[row], b[row]
        model = fitlog(x[tr], y[tr], 0.04)
        plain[row[te], slot[te]] = model.decision_function(x[te])
        model = fitlog(np.column_stack([x[tr], cond[tr]]), y[tr], 0.04)
        v = model.coef_[0]
        joint[row[te], slot[te]] = x[te] @ v[: x.shape[1]] + model.intercept_[0]
        terms[b] = g["edge"][b] @ v[x.shape[1] :]
        coef.append(v[x.shape[1] :])
        if m % 10 == 0:
            print(split, m, len(groups), flush=True)
    np.testing.assert_array_equal(use, seen)
    assert np.isfinite(terms).all()
    np.savez(path(split), use=use, plain=plain, joint=joint, terms=terms, coef=coef)


def evaluate(g, idx, unary, terms):
    code = (targets() > 0) @ BITS
    parts = []
    for s in range(0, len(idx), 512):
        u = idx[s : s + 512]
        live = g["live"][u]
        p = distribution(unary[u], None if terms is None else terms[u], live)
        v = losses(p, code[u], SETS[code[u]], live, live)
        delta = p[:, 0]
        v["activity"] = (delta - (code[u] == 0)) ** 2
        parts.append(v)
    return {
        key: np.concatenate([part[key] for part in parts]).astype(float)
        for key in parts[0]
        if key not in ("duel", "other")
    }


def append(rows, split, d, g, ix, old, new, ref, model, detail=False):
    masks = dict(all=ix >= 0)
    if detail:
        masks.update(
            pre=~g["post"][ix], post=g["post"][ix], cold=g["hidden"][ix] & g["quiet"][ix], exposed=~g["hidden"][ix]
        )
    for scope, take in masks.items():
        frame = d.iloc[ix[take]]
        w = np.ones(len(frame)) / len(frame)
        for name in new:
            x = old[name][take]
            y = new[name][take]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=name,
                    ref=ref,
                    model=model,
                    n=len(x),
                    base=x.mean(),
                    score=y.mean(),
                    gain=(x - y).mean(),
                    **compare(frame, x - y, w),
                )
            )


def score(d, g):
    rows = []
    for split in SPLITS:
        z = bank(split)
        ix = np.flatnonzero(z["use"])
        old = evaluate(g, ix, z["plain"], None)
        new = evaluate(g, ix, z["joint"], z["terms"])
        append(rows, split, d, g, ix, old, new, "plain", "joint", split == "strict")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "strandfit.csv", index=False)
    print(
        df.query("split=='strict' and (scope=='all' or task=='margin')")[
            ["scope", "task", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    d = development()[0]
    n = len(load_forecasts()[0])
    g = grid()
    if args.split:
        fit(args.split, d, n, g)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, d, n, g)
    score(d, g)


if __name__ == "__main__":
    main()
