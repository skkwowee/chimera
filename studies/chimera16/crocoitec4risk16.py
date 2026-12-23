"""Forecast losses of site control by integrating casualty subsets.

Use the same 11 margin probabilities as the clock model. Within each
margin allocate probability to combinations of deaths in proportion
to independent marginal odds. This restores the learned net margin
but only approximates dependence between specific players. For each
scenario freeze site order, geometry and HP at prediction time and
remove casualties. Actual deaths select training features only. For
controls rotate the risks among living teammates or equalize within
each side while keeping margin probabilities and coefficients fixed.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, groups, m, plans, truth
from crocoitebuylinear16 import approach, models, rotate
from crocoitebuynet16 import FILE
from crocoitebuystrata16 import slices
from crocoitescore16 import e

BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1
COUNT = BITS.sum(1)
BIN = 5 + COUNT[None, :] - COUNT[:, None]


def loss_table(d, z):
    live = z["live"]
    a = approach(d, dict(x=z["x"][:, [2, 2]], r=z["r"], live=live))[:, :, :, 0]
    order = np.argsort(-a[:, :5].sum(1), axis=1, kind="stable")
    reach = np.take_along_axis(a, order[:, None], axis=2)
    hp = z["x"][:, 2, :, 5] / 100
    out = []
    for sl in (slice(0, 5), slice(5, 10)):
        v = reach[:, sl]
        peak = v.max(1)[:, None] - (v[:, None] * (1 - BITS)[None, :, :, None]).max(2)

        def centered(w, sl=sl):
            valid = live[:, sl, None]
            c = w - valid * w.sum(1, keepdims=True) / valid.sum(1, keepdims=True)
            return BITS @ c

        out.append(np.concatenate([peak, centered(v), centered(v * hp[:, sl, None])], 2))
    return out


def sideweight(p, live):
    p = np.where(live, p.clip(1e-6, 1 - 1e-6), 0.0)
    return np.where(BITS, p[:, None], 1 - p[:, None]).prod(2)


def allocations(p, live):
    t = sideweight(p[:, :5], live[:, :5])
    c = sideweight(p[:, 5:], live[:, 5:])
    w = t[:, :, None] * c[:, None, :]
    total = (t @ (COUNT[:, None] == np.arange(6)))[:, :, None] * (c @ (COUNT[:, None] == np.arange(6)))[:, None, :]
    mass = np.stack([np.diagonal(total, offset=i, axis1=1, axis2=2).sum(1) for i in range(-5, 6)], 1)
    return w / mass[:, BIN].clip(1e-70)


def fit(x, z, tab, win, dead, delta, cv, forecast):
    live = z["live"]
    p = forecast[:, :10].astype(float)
    margin = forecast[:, 10:21].astype(float)
    wrong = np.take_along_axis(p, rotate(live), 1)
    same = p.reshape(-1, 2, 5).sum(2) / live.reshape(-1, 2, 5).sum(2)
    flat = same.repeat(5, axis=1) * live
    np.testing.assert_allclose((wrong * live).sum(1), p.sum(1), atol=1e-6)
    rows = np.arange(len(x))
    codes = dead.reshape(-1, 2, 5).astype(int) @ (1 << np.arange(5))
    observed = tab[1][rows, codes[:, 1]] - tab[0][rows, codes[:, 0]]
    scores = {"clock": np.zeros(len(x))}
    specs = {"peak": 2, "reach": 4, "health": 6}
    for name in specs:
        for control in ("", "wrong", "flat"):
            scores[name + control] = np.zeros(len(x))
    # Losing the forward player need not cost reach when backup is near.
    # Score an absolute .20 drop on the site with more T pressure.
    drop = np.stack([v[:, :, 0] >= 0.20 for v in tab], 1)
    expected = {k: np.zeros((len(x), 2)) for k in ("aligned", "wrong", "flat")}
    actual = np.stack([drop[rows, i, codes[:, i]] for i in range(2)], 1)
    for tr, te in zip(*cv, strict=True):
        design, st = m.transform(x, tr)
        test = st(x[te])
        core = np.c_[design, 4 * delta[tr]]
        b = m.logistic(core, win[tr], penalty=120)
        y = m.expit((test @ b[:-1])[:, None] + 4 * np.arange(-5, 6) * b[-1])
        scores["clock"][te] = (y * margin[te]).sum(1)
        coef = {k: m.logistic(np.c_[core, 4 * observed[tr, :n]], win[tr], penalty=120) for k, n in specs.items()}
        ids = np.flatnonzero(te)
        for start in range(0, len(ids), 384):
            ix = ids[start : start + 384]
            prob = {}
            for label, risk in [("", p), ("wrong", wrong), ("flat", flat)]:
                prob[label] = allocations(risk[ix], live[ix]) * margin[ix][:, BIN]
                np.testing.assert_allclose(prob[label].sum((1, 2)), 1, atol=4e-6)
                output = expected[label or "aligned"]
                output[ix, 0] = (prob[label].sum(2) * drop[ix, 0]).sum(1)
                output[ix, 1] = (prob[label].sum(1) * drop[ix, 1]).sum(1)
            for key, n in specs.items():
                b = coef[key]
                line = st(x[ix]) @ b[: -n - 1]
                shift = 4 * (BIN - 5) * b[-n - 1]
                t, c = (4 * v[ix, :, :n] @ b[-n:] for v in tab)
                outcome = m.expit(line[:, None, None] + shift + c[:, None, :] - t[:, :, None])
                for label, w in prob.items():
                    scores[key + label][ix] = (outcome * w).sum((1, 2))
    return scores, actual, expected


def main():
    d, z, f = data(FILE)
    x = models(d, z)["clock"]
    win = d.win.to_numpy()[z["r"]].astype(float)
    dead, delta, _, _ = truth(z)
    tab = loss_table(d, z)
    units = groups(z)
    units["balanced"] = plans(z, slices(d, z)["balanced"])["round"]
    units["late"] = plans(z, (z["t"] - z["start"]) >= 75 * 64)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        score, actual, expected = fit(x, z, tab, win, dead, delta, cv, f[split + "_combined"])
        for i, side in enumerate(("T", "CT")):
            p = expected["aligned"][:, i]
            ticks = np.where(dead, z["die"], 999).reshape(-1, 2, 5)[:, i]
            need = tab[i][:, 31 - (1 << np.arange(5)), 0] < 0.2
            delay = (ticks * need).max(1)
            assert ((delay[actual[:, i]] > 0) & (delay[actual[:, i]] <= 128)).all()
            for cut in (0.35, 0.5, 0.7):
                ids = e.first_crossing(z, p, cut)
                hit = ids[actual[ids, i]]
                if not len(hit):
                    continue
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope="first",
                        design="aligned",
                        endpoint=side,
                        n=len(ids),
                        eligible=len(np.unique(z["r"])),
                        cut=cut,
                        hits=len(hit),
                        forecast=p[ids].mean(),
                        observed=len(hit) / len(ids),
                        median_s=np.median(delay[hit]) / 64,
                    )
                )
                if split == "strict" and cut == 0.5:
                    for mask in (actual[ids, i], ~actual[ids, i]):
                        if mask.any():
                            idx = ids[mask][p[ids[mask]].argmax()]
                            meta = d.iloc[z["r"][idx]]
                            print(
                                side,
                                meta.demo,
                                meta["round"],
                                z["t"][idx],
                                p[idx],
                                actual[idx, i],
                                delay[idx] / 64,
                                win[idx],
                                need[idx],
                                ticks[idx],
                                flush=True,
                            )
        for scope, (r, reduce) in units.items():
            risk = {k: reduce((v - actual) ** 2) for k, v in expected.items()}
            for ref in ("wrong", "flat"):
                g.summarize(
                    rows,
                    d.iloc[r].reset_index(drop=True),
                    "drop",
                    split,
                    scope,
                    ref + "_vs_aligned",
                    ["T", "CT"],
                    risk[ref],
                    risk["aligned"],
                )
            err = {k: reduce(((p - win) ** 2)[:, None]) for k, p in score.items()}
            for k in ("peak", "reach", "health"):
                for ref in ("clock", k + "wrong", k + "flat"):
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "price",
                        split,
                        scope,
                        ref + "_vs_" + k,
                        ["win"],
                        err[ref],
                        err[k],
                    )
            if scope == "round":
                print(split, {k: round(float(v.mean()), 7) for k, v in err.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4risk.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
