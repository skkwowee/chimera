"""Price the three ordered path forecasts with the richer matched design.

Apply identical direct and branch inputs on each split. Postplant the
three models use the same linked forecast as braidwin. Before planting,
compare the original linked distribution with each new all-cause law,
and a replacement of names only. Frozen benchmark updates are exploratory.
"""

import argparse

import numpy as np
import pandas as pd
from braidwin16 import design, update
from commitjoint16 import fitlog
from gaplift16 import references
from history16 import OUT, development, load_forecasts
from order16 import weights
from pressmatch16 import compare
from scipy.special import expit
from strandcount16 import data
from strandfit16 import SPLITS, bank
from strandgrid16 import grid, targets
from strandmerge16 import calibrate
from strandvalue16 import actors, surface
from strandvalue16 import path as baseline
from volleyfirst16 import folds
from weavefit16 import distribution
from weavegrid16 import CELL, SETS


def path(split):
    return OUT / f"braidblend-{split}-local.npz"


def build(split):
    d, z = data()
    g = grid()
    z = design(g, z)
    use, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    ix = np.flatnonzero(use & z["pre"])
    with np.load(baseline(split)) as f:
        held = f["held"]
        np.testing.assert_array_equal(use, f["use"])
    with np.load(OUT / f"braidrate-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], ix)
    laws = {k: np.load(OUT / f"braidrate-{split}-{k}-local.npy", mmap_mode="r") for k in ["pressure", "attack", "rate"]}
    identity = actors(g)
    loss = targets() > 0
    fit = bank(split)
    out = {k: np.zeros(len(d)) for k in ["wide", "linked", "names", *laws]}
    for step, (tr, te) in enumerate(groups):
        for pre in [True, False]:
            m = z["pre"] == pre
            a, b = tr & m, te & m
            if not b.any():
                continue
            x = z["line"] if pre else z["rich"]
            out["wide"][b] = fitlog(x[a], z["win"][a]).predict_proba(x[b])[:, 1]
            logits, price = surface(z, identity, loss, a, b, pre, True)
            rows = np.flatnonzero(b)
            for s in range(0, len(rows), 256):
                j = slice(s, s + 256)
                u = rows[j]
                cost = expit(logits[j][:, CELL] + price[j] @ SETS.T)
                raw = distribution(fit["joint"][u], fit["terms"][u], g["live"][u])
                linked = calibrate(raw, held[u])
                out["linked"][u] = (cost * linked).sum(1)
                if pre:
                    loc = np.searchsorted(ix, u)
                    np.testing.assert_array_equal(ix[loc], u)
                    for k, p in laws.items():
                        out[k][u] = (p[loc] * cost).sum(1)
                    out["names"][u] = (calibrate(laws["attack"][loc], held[u]) * cost).sum(1)
                else:
                    for k in ["names", *laws]:
                        out[k][u] = out["linked"][u]
        if step % 20 == 0:
            print(split, step, flush=True)
    for p in out.values():
        assert ((p[use] > 0) & (p[use] < 1)).all()
    np.savez(path(split), use=use, **out)


def score():
    d = development()[0]
    g = grid()
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            use = f["use"]
            out = {k: f[k][use] for k in f.files if k != "use"}
        frame = d.iloc[use]
        y = frame.win.to_numpy()
        w = weights(frame)
        masks = dict(all=use[use])
        if split == "strict":
            masks.update(open=~g["hidden"][use], cold=g["quiet"][use] & g["hidden"][use], pre=~g["post"][use])
        for scope, m in masks.items():
            fr = frame.iloc[m]
            for ref in ["wide", "linked", "attack"]:
                for key in ["linked", "pressure", "attack", "rate", "names"]:
                    if ref == key or (ref == "attack" and key != "pressure"):
                        continue
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            ref=ref,
                            model=key,
                            **compare(fr, y[m], out[ref][m], out[key][m], weights(fr)),
                        )
                    )
        if split in ["maps", "teams"]:
            for name, prior in references(split, y, w).items():
                for k in ["linked", "pressure", "attack", "rate"]:
                    p = update(prior, out[k], out["wide"])
                    rows.append(dict(split=split, scope=name, ref="base", model=k, **compare(frame, y, prior, p, w)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "braidblend.csv", index=False)
    print(
        df.query("scope in ['all','candidate'] and model=='pressure'")[
            ["split", "scope", "ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    if opts.split:
        build(opts.split)
    else:
        if not opts.score:
            for name in SPLITS:
                build(name)
        score()
