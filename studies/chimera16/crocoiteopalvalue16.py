"""Compare ordered paths and all-cause residual counts on matched boards."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitegarnetassign16 import FREQ, fuse
from crocoitegarnetfocus16 import FILE as LAW
from crocoitegarnetprice16 import build, m, objective, price, terms
from crocoiteopalchain16 import FILE, MASK, STEP, TABLE, C, T, g, get, minimum, project


def make_table(feed, cv, y, obs, delta, t, c):
    tab = np.zeros_like(t, dtype=float)
    for train, test in zip(*cv, strict=True):
        i = np.flatnonzero(train)
        j = np.flatnonzero(test)
        xx, st = m.transform(feed, i)
        beta = m.logistic(np.c_[xx, obs[i]], y[i], penalty=120)
        logits = (st(feed[j]) @ beta[:-4])[:, None] + delta[j] @ beta[-4:]
        tab[j] = np.where((t[j] > 0) & (c[j] > 0), m.expit(logits), (c[j] == 0).astype(float))
    return tab


def reweight(law, target):
    mass = law @ FREQ
    assert target[mass == 0].sum() < 1e-7
    out = law * ((target / mass.clip(1e-100)) @ FREQ.T)
    np.testing.assert_allclose(out @ FREQ, target, atol=1e-7)
    return out


def main():
    z, d, a, x, _ = build()
    _, make = objective(z, d, a)
    rows = []
    with np.load(FILE) as f, np.load(MASK) as b, np.load(STEP) as step, np.load(TABLE) as prior, np.load(LAW) as model:
        s = f["s"]
        v = get(step, 32)
        ix = np.searchsorted(a["s"], s)
        for other in (v["s"], b["s"], prior["s"][ix], model["s"], a["s"][ix]):
            np.testing.assert_array_equal(s, other)
        feed = np.c_[x["both"][ix], make("full")[ix]]
        y = a["win"][ix]
        actual = b["y"][:, :, 0]
        live = b["live"]
        obs, delta, t, c, _ = terms(z, s, live, actual)
        truth = f["total"]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(
            dict(r=ids),
            r,
            dict(all=s >= 0, first=a["init"][ix], clear=z["view"][s, 7].any((1, 2)), late=a["thin"][ix] <= 2),
        )
        lo, hi = minimum(v["feed"])
        margin = np.eye(11)[5 + C - T]
        index = np.arange(len(s))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            key = split + "_"
            sel = FREQ.argmax(0)
            table = make_table(feed, (tr[:, s], te[:, s]), y, obs, delta[:, sel], t[:, sel], c[:, sel])
            path = project(v[key + "full"].astype(float), v["feed"])["path"]
            illegal = prior["illegal"][ix]
            odds = dict(pair=price(prior[split][ix], path, illegal))
            law = model[key + "fresh"].astype(float)
            law[(t == 0) & (c == 0)] = 0
            law /= law.sum(1, keepdims=True)
            garnet = fuse(law, path, v["feed"], illegal) @ FREQ
            clean = path * (~illegal)
            clean /= clean.sum(1, keepdims=True)
            floor = np.zeros_like(garnet)
            np.add.at(floor, (index[:, None], 6 * lo + hi), clean)
            modes = {k: f[key + k] for k in ("prior", "old", "roster", "fresh")}
            modes.update(garnet=garnet, floor=floor, raw=law @ FREQ)
            costs = {}
            for mode, p in modes.items():
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                odds[mode] = (table * p).sum(1)
                vals = [
                    ((p - np.eye(36)[truth]) ** 2).sum(1),
                    -np.log(p[index, truth].clip(1e-12)),
                    ((p @ margin - margin[truth]) ** 2).sum(1),
                ]
                for mask in (T + C >= 3, (T > 0) & (C > 0), T + C == 0):
                    vals.append((p @ mask - mask[truth]) ** 2)
                costs[mode] = np.column_stack(vals)
            score(rows, d, plan, split, "counts", costs, ["exact", "nll", "margin", "three", "both", "quiet"], "fresh")
            prices = {k: np.c_[(p - y) ** 2, -np.log(np.where(y, p, 1 - p).clip(1e-8))] for k, p in odds.items()}
            for ref in ("fresh", "pair"):
                score(rows, d, plan, split, "price", prices, ["win", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteopalvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
