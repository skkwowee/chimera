"""Integrate conditional supporter forecasts into T win estimates.
Use realized aggregate counts for training, forecast counts in held series."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import BASE, curves, m, setup
from crocoitepivotchain16 import FILE as PRIOR
from crocoitepivotchain16 import build, cohort, development, g, labels, sample
from crocoitepivothelp16 import opening, responses
from crocoitepivotscore16 import score, units
from crocoitepivottransfer16 import FILE as TRANSFER
from crocoitepulsevalue16 import updated
from crocoitewhotrade16 import FILE


def counts(p, ids, n):
    return np.column_stack([np.bincount(ids, weights=a, minlength=n) for a in p.T])


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, y, take, masks = build(z)
    code = labels(z, w)
    truth = np.eye(4)[code]
    hit, clean, protect, trade, death = responses(z, b, r, u)
    np.testing.assert_array_equal(trade, code[take] == 0)
    np.testing.assert_array_equal(np.isfinite(hit), code[take] != 3)
    obs = truth[take]
    whole = setup(z)[0]
    use = np.flatnonzero(cohort(z))
    ix = opening(z)[1]
    x = updated(d, z)[use]
    n = len(x)
    win = d.win.to_numpy()[whole["r"]].astype(float)
    sign = np.where(whole["j"] < 5, 1.0, -1.0)
    group = units(b, r, dict(all=u >= 0, t=u < 5, ct=u >= 5))
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as earlier, np.load(BASE) as h, np.load(TRANSFER) as old:
        for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            core = curves(h, whole, split)
            bank = curves(f, b, split)
            bank["base"] = curves(earlier, b, split)["full"]
            prior = core["prior"][ix]
            raw = bank.pop("direct")[:, 0]
            prob = curves(old, b, split)
            loss = {}
            project = {}
            for k, p in bank.items():
                loss[k] = np.c_[((p - obs) ** 2).sum(1), (p - obs) ** 2]
                project[k] = p[:, :3]
            score(rows, d, group, split, "event", loss, ["all", "trade", "before", "late", "none"], "full")
            score(
                rows,
                d,
                group,
                split,
                "trade",
                dict(direct=((raw - obs[:, 0]) ** 2)[:, None], multi=loss["full"][:, 1:2]),
                ["trade"],
                "multi",
            )
            pred = dict(prior=prior)
            mask = masks["hidden"]
            indices = np.searchsorted(use, w[mask])
            features = counts(truth[mask, :3], indices, n)
            for kind in ("separate", "hit", "trade"):
                if kind == "separate":
                    target = features
                    preds = project
                elif kind == "hit":
                    target = features.sum(1, keepdims=True)
                    preds = {k: v.sum(1, keepdims=True) for k, v in project.items()}
                    preds["binary"] = prob["full"][:, None]
                else:
                    target = features[:, :1]
                    preds = {"full": project["full"][:, :1], "direct": raw[:, None]}
                hold = {k: counts(v, r, len(ix)) for k, v in preds.items()}
                for k in hold:
                    pred[kind + "_" + k] = np.zeros(len(ix))
                for tr, te in zip(*cv, strict=True):
                    train = tr[use]
                    test = te[use[ix]]
                    a, st = m.transform(x, train)
                    base = st(x[ix[test]])
                    beta = m.logistic(np.c_[a, 3 * sign[train, None] * target[train]], win[train], penalty=120)
                    for k, v in hold.items():
                        design = np.c_[base, 3 * sign[ix[test], None] * v[test]]
                        estimate = m.expit(design @ beta)
                        pred[kind + "_" + k][test] = (prior[test] + estimate - core["linear"][ix[test]]).clip(0, 1)
            yes = np.bincount(r, minlength=len(ix)) > 0
            sub = dict(candidates=(b["r"][yes], lambda v, yes=yes: v[yes]))
            score(
                rows,
                d,
                sub,
                split,
                "win",
                {k: ((p - win[ix]) ** 2)[:, None] for k, p in pred.items()},
                ["win"],
                "prior",
            )
            score(
                rows,
                d,
                sub,
                split,
                "geometry",
                {k: ((p - win[ix]) ** 2)[:, None] for k, p in pred.items()},
                ["win"],
                "separate_full",
            )
            for k, p in (("full", bank["full"][:, 0]), ("direct", raw)):
                ids = np.lexsort((u, -p, r))
                ids = ids[np.unique(r[ids], return_index=True)[1]]
                for cut in (0.1, 0.15, 0.2, 0.3):
                    sel = ids[p[ids] >= cut]
                    if len(sel):
                        rows.append(
                            dict(
                                panel="alert",
                                scope="trade",
                                split=split,
                                design=k,
                                n=len(sel),
                                cut=cut,
                                hits=trade[sel].sum(),
                                forecast=p[sel].mean(),
                                observed=trade[sel].mean(),
                            )
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewhovalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
