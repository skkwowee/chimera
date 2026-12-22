"""Vanadinite. Recompute positions held and strength after a trade.
Fold the 301 branches into no opening, one of ten victims unanswered,
or one of 25 cross-team pairs lost. Ignore subsequent deaths in this
representation. Re-evaluate team resources and which site has greater
T access at each possible roster. Use train outcomes for the round fit,
then average over forecast probabilities. Compare preserving the same
loss counts while rotating casualties within teams. Development only.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align, rotate
from mimetitefocus16 import FILE as REF
from mimetitefocus16 import development, direct, estimate, forms, g, law, load, m, masks, read, roster
from mimetiteprice16 import objective
from vanadinitescore16 import FILE, labels, table


def dist(p):
    v = table(p)
    one = v[:, :, :, 0].sum(2)
    pair = v[:, :, :, 1:].sum(3)
    both = pair[:, :5] + pair[:, 5:].transpose(0, 2, 1)
    return np.column_stack([p[:, 0], one, both.reshape(-1, 25)])


def states(z):
    v, k, _, trade, *_ = labels(z)
    t = np.where(v < 5, v, k)
    c = np.where(v < 5, k, v - 5)
    truth = np.where(trade, 11 + 5 * t + c, v + 1)
    keep = np.ones((36, 10), bool)
    keep[1:11] = ~np.eye(10, dtype=bool)
    a, b = np.indices((5, 5)).reshape(2, -1)
    keep[11 + a * 5 + b, a] = False
    keep[11 + a * 5 + b, b + 5] = False
    assert (z["live"] | keep[truth]).all()
    return truth, keep


def shifted(z, p):
    ix = np.arange(len(p))[:, None]
    peer = np.where(z["live"], rotate(z["live"]), np.arange(10))
    a, b = np.indices((5, 5)).reshape(2, -1)
    cols = np.c_[np.zeros(len(p), int), peer + 1, 11 + peer[:, a] * 5 + peer[:, 5 + b] - 5]
    return p[ix, cols]


def info(z, w):
    with np.load(RAYS) as f:
        x = f["pose"][align(f, z)]
    kit = np.stack(
        [np.ones_like(x[:, :, 5]), x[:, :, 5] / 100, x[:, :, 6] / 100, x[:, :, 7] / 4500, x[:, :, 7] > 2898], 2
    )
    a = objective(z, w)[0]
    return kit, a, np.where(z["u"] < 5, 1.0, -1.0), w["post"]


def design(state, live, version):
    kit, a, sign, post = state
    if version == "resort":
        swap = ((a[:, :5, 1] - a[:, :5, 0]) * live[:, :5]).sum(1) > 0
        a = np.where((swap & ~post)[:, None, None], a[:, :, ::-1], a)

    def ledger(i):
        team = live[:, i]
        count = (kit[:, i] * team[:, :, None]).sum(1)
        reach = a[:, i] * team[:, :, None]
        return count, reach.max(1), reach.sum(1)

    t, u, f = ledger(slice(0, 5))
    c, v, h = ledger(slice(5, 10))
    size = t[:, 0] + c[:, 0]
    net = t - c
    base = np.c_[
        sign,
        sign * post,
        sign[:, None] * net,
        sign * np.log((t[:, 0] + 0.5) / (c[:, 0] + 0.5)),
        sign * net[:, 1] / (1 + size),
        sign * ((t[:, 0] == 0) * 1.0 - (c[:, 0] == 0)),
    ]
    if version == "supply":
        return base
    return np.c_[base, sign[:, None] * np.c_[u[:, 0], f[:, 0], v[:, 0], h]]


def fit(z, cv, w, truth, keep, probs, version):
    state = info(z, w)
    y = z["win"].astype(float)
    live = z["live"]
    x = design(state, live & keep[truth], version)
    # Store fold-specific slopes and scaling once for evaluation.
    params = []
    for tr, te in zip(*cv, strict=True):
        a, _ = m.transform(x, tr)
        coef = m.logistic(a, y[tr], penalty=120)
        params.append((te, x[tr].mean(0), x[tr].std(0).clip(0.025), coef))
    result = {k: np.zeros(len(y)) for k in probs}
    for j, mask in enumerate(keep):
        val = design(state, live & mask, version)
        pred = np.zeros(len(y))
        for te, mu, sd, b in params:
            pred[te] = m.expit(b[0] + ((val[te] - mu) / sd).clip(-5, 5) @ b[1:])
        for k, p in probs.items():
            result[k] += p[:, j] * pred
    return result


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    compact = np.c_[core, forms(z, w, core)["only"][0]]
    truth, keep = states(z)
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(z[key], f[key])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = dist(bank[split])
            probs = dict(named=p, wrong=shifted(z, p))
            for pp in probs.values():
                np.testing.assert_allclose(pp.sum(1), 1, atol=2e-6)
            mass = law(f[split + "_none"], z) @ np.eye(11)[j - i + 5]
            pred = dict(base=(mass * estimate(z, cv, compact, b - a)).sum(1))
            for name in ("supply", "fixed", "resort"):
                out = fit(z, cv, w, truth, keep, probs, name)
                pred[name] = out["named"]
                if name == "resort":
                    pred["wrong"] = out["wrong"]
            pred["direct"] = direct(z, cv, design(info(z, w), z["live"], "resort"))
            pred["blend"] = (pred["base"] + pred["resort"]) / 2
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for v, u in [(k, "resort") for k in ("base", "fixed", "supply", "wrong", "direct")] + [
                    ("base", "blend")
                ]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, v + "_vs_" + u, ["win"], loss[v][ix], loss[u][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadinitepost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
