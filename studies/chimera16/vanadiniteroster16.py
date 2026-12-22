"""Vanadinite. Include every two-second loss at the new roster price.
Recompute the team ledger after all observed deaths in training. For
held data, average the ledger of each feasible five-player set at a
given team loss count. Use the forecast joint distribution of counts.
This plug-in approximation ignores variation within those ledgers.
"""

import numpy as np
import pandas as pd
from pyromorphitescore16 import CODE, COUNT, FILE, SETS, costs, distributions, targets
from vanadinitepost16 import REF, development, estimate, forms, g, info, law, load, m, masks, read, roster


def components(z, w):
    kit, access, sign, post = info(z, w)
    live = z["live"]
    out = []
    for j in range(kit.shape[2]):
        q = kit[:, :, j] * live
        out.append(q.reshape(-1, 2, 5) @ (1 - SETS.T))
    for j in range(2):
        best, total = costs(access[:, :, j])
        s = access[:, :, j].reshape(-1, 2, 5)
        out.extend([s.max(2, keepdims=True) - best, s.sum(2, keepdims=True) - total])
    return np.stack(out, -1).astype("f"), sign, post


def inputs(t, c, sign, post, style):
    net = t[:, :5] - c[:, :5]
    n = t[:, 0].clip(min=0)
    h = c[:, 0].clip(min=0)
    size = n + h
    zero = (n < 0.5) * 1.0 - (h < 0.5)
    base = np.c_[
        sign,
        sign * post,
        sign[:, None] * net,
        sign * np.log((n + 0.5) / (h + 0.5)),
        sign * net[:, 1] / (1 + size),
        sign * zero,
    ]
    x = np.c_[base, sign[:, None] * np.c_[t[:, 5:7], c[:, 5:7], c[:, 8]]]
    if style == "wide":
        x = np.c_[
            x,
            sign * np.maximum(t[:, 5] - c[:, 5], t[:, 7] - c[:, 7]),
            sign * np.maximum(t[:, 6] - c[:, 6], t[:, 8] - c[:, 8]),
        ]
    return x


def average(p, ledger):
    code = np.eye(6)[COUNT].astype("f")
    p = p.astype("f")
    denom = (p @ code).clip(min=1e-15)
    return np.stack([((p * q) @ code) / denom for q in np.moveaxis(ledger, -1, 0)], -1)


def predict(z, cv, truth, sign, post, mean, mass, style):
    x = inputs(truth[:, 0], truth[:, 1], sign, post, style)
    result = {k: np.zeros(len(x)) for k in mean}
    for tr, te in zip(*cv, strict=True):
        a, st = m.transform(x, tr)
        coef = m.logistic(a, z["win"][tr].astype(float), penalty=120)
        idx = np.flatnonzero(te)
        for key, f in mean.items():
            for j in np.array_split(idx, 1 + len(idx) // 2048):
                r, b = np.nonzero(mass[j] > 0)
                ix = j[r]
                t = f[ix, 0, b // 6]
                c = f[ix, 1, b % 6]
                features = inputs(t, c, sign[ix], post[ix], style)
                weighted = m.expit(st(features) @ coef) * mass[ix, b]
                result[key][j] = np.bincount(r, weights=weighted, minlength=len(j))
    return result


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    core, us, them, a, b = roster(z)
    compact = np.c_[core, forms(z, w, core)["only"][0]]
    ledger, sign, post = components(z, w)
    idx = targets(z)[-1].reshape(-1, 2, 5) @ CODE
    truth = ledger[np.arange(len(idx))[:, None], np.arange(2), idx]
    rows = []
    i, j = np.indices((6, 6)).reshape(2, -1)
    with np.load(REF) as f:
        for k in ("r", "t", "u"):
            np.testing.assert_array_equal(f[k], z[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = f[split + "_none"].astype(float)
            price = estimate(z, cv, compact, b - a)
            base = (law(mass, z) * price[:, j - i + 5]).sum(1)
            mean = {k: average(p, ledger) for k, p in distributions(bank[split], z["live"]).items()}
            pred = predict(z, cv, truth, sign, post, mean, mass, "fixed")
            pred["wide"] = predict(z, cv, truth, sign, post, dict(named=mean["named"]), mass, "wide")["named"]
            pred.update(base=base, blend=(base + pred["named"]) / 2)
            loss = {k: ((p - z["win"]) ** 2)[:, None] for k, p in pred.items()}
            print(split, {k: round(float(v.mean()), 7) for k, v in loss.items()}, flush=True)
            for scope, ix in masks(z, w, us, them).items():
                for v, u in [(k, "named") for k in ("base", "flat", "wrong")] + [("named", "wide"), ("base", "blend")]:
                    g.summarize(
                        rows, meta.iloc[ix], "brier", split, scope, v + "_vs_" + u, ["win"], loss[v][ix], loss[u][ix]
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadiniteroster.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
