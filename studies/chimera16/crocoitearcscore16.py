"""Casualty counts and round odds with equal weight per round.
Fit prices on actual margins within training only. At inference
integrate over predicted counts from the triggering shooter's side.
Same-tick triggers share one vote in the first-tick report.
"""

import numpy as np
import pandas as pd
from crocoitearcnet16 import FILE
from mimetitebridge16 import development, forms, g, law, load, m, read, roster

NAMES = ["joint", "margin", "loss", "kill", "both", "level", "none", "win"]


def metrics(z, cv, core, context, a, b, banks):
    y = z["win"].astype(float)
    truth = np.eye(36)[6 * a + b]
    i, j = np.indices((6, 6)).reshape(2, -1)
    matrix = np.eye(11)[5 + j - i]
    state = np.c_[i > 0, j > 0, (i > 0) & (j > 0), (i == j) & (i > 0), i + j == 0].astype(float)
    prices = np.zeros((len(y), 11))
    direct = np.zeros(len(y))
    h, scale = context
    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(core, tr)
        v, sc = m.transform(h, tr)
        x = np.c_[base, v[:, 1:] * scale]
        test = np.c_[st(core[te]), sc(h[te])[:, 1:] * scale]
        coef = m.logistic(np.c_[x, 4 * (b - a)[tr]], y[tr], penalty=120)
        prices[te] = m.expit((test @ coef[:-1])[:, None] + 4 * np.arange(-5, 6) * coef[-1])
        direct[te] = m.expit(test @ m.logistic(x, y[tr], penalty=120))
    errors = {}
    preds = {}
    for name, p in banks.items():
        mass = law(p, z)
        diff = mass - truth
        prob = ((mass @ matrix) * prices).sum(1)
        errors[name] = np.c_[(diff**2).sum(1), ((diff @ matrix) ** 2).sum(1), (diff @ state) ** 2, (prob - y) ** 2]
        preds[name] = np.c_[mass @ state, prob]
    return errors, preds, direct


def plans(z, mask):
    ids = np.flatnonzero(mask)
    r, inv = np.unique(z["r"][ids], return_inverse=True)
    first = np.full(len(r), np.inf)
    np.minimum.at(first, inv, z["t"][ids])
    tied = z["t"][ids] == first[inv]

    def avg(v, which):
        counts = np.bincount(inv[which])
        return np.column_stack([np.bincount(inv[which], col) / counts for col in v[ids[which]].T])

    return dict(
        rows=(z["r"][ids], lambda v: v[ids]),
        round=(r, lambda v: avg(v, slice(None))),
        first=(r, lambda v: avg(v, tied)),
    )


def score(file, output, reference=None):
    z, _, bank = read(file)
    d = development()[0]
    core, us, them, a, b = roster(z)
    context = forms(z, load(z), core)["only"]
    units = plans(z, np.ones(len(a), bool))
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {key.removeprefix(split + "_"): v for key, v in bank.items() if key.startswith(split + "_")}
        if reference is not None:
            with np.load(reference) as ref:
                for key in ("r", "t", "u"):
                    np.testing.assert_array_equal(bank[key], ref[key])
                pred["prior"] = ref[split + "_full"]
        err, _, direct = metrics(z, cv, core, context, a, b, pred)
        for scope, (r, reduce) in units.items():
            meta = d.iloc[r].reset_index(drop=True)
            mat = {k: reduce(v) for k, v in err.items()}
            for name, v in mat.items():
                if name != "full":
                    g.summarize(rows, meta, "brier", split, scope, name + "_vs_full", NAMES, v, mat["full"])
            g.summarize(
                rows,
                meta,
                "brier",
                split,
                scope,
                "direct_vs_full",
                ["win"],
                reduce(((direct - z["win"]) ** 2)[:, None]),
                mat["full"][:, [-1]],
            )
            if scope == "round":
                print(split, {name: v.mean(0)[[0, -1]].round(6).tolist() for name, v in mat.items()})
    pd.DataFrame(rows).to_csv(m.OUT / output, index=False, float_format="%.10f")


if __name__ == "__main__":
    score(FILE, "crocoitearcscore.csv")
