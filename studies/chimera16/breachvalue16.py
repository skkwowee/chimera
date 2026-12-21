"""Fold-matched round odds from victim sets and C4 access.

Observed labels enter payoff training and an isolated diagnostic only.
Sum over 56 victim sets and four possible C4 outcomes. The conditional
and product forecasts share both marginal distributions. A second
control uses the direct C4 model independent of the exchange. Compare
each update to the held ordered-kill pressure forecast, the matching
casualty-only model and a direct round fit on all access features.
"""

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import MASK, grid
from commitjoint16 import data, fitlog
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from replymix16 import load
from scipy.special import expit, logit
from volleyfirst16 import folds


def changes(g):
    live = g["live"]
    sizes = live.reshape(len(live), 2, 5).sum(2)
    lost = MASK.reshape(56, 2, 5).sum(2)
    remain = sizes[:, None] - lost
    late = np.exp(-(115 - g["clock"]) / 30)
    z = np.concatenate(
        [
            np.broadcast_to(3 * lost, remain.shape),
            3 * (remain == 0),
            ((remain == 1) & (sizes[:, None] >= 2)),
            lost / sizes[:, None],
            lost * late[:, None, None],
        ],
        axis=2,
    )
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)
    detail = np.stack([(g[k] * sign) @ MASK.T for k in ["health", "gear", "carrier"]], axis=2)
    return np.concatenate([z, detail], axis=2)


def verdict(dev, split, idx, pred, contrasts):
    with np.load(OUT / f"costvalue-{split}-benchmark-local.npz") as f:
        p = f["base"]
    variants = dict(state=p)
    ok = (p[idx] > 0) & (p[idx] < 1)
    for key, q in pred.items():
        if key == "state":
            continue
        copy = p.copy()
        copy[idx[ok]] = expit(logit(p[idx[ok]]) + 0.5 * (logit(q[ok]) - logit(pred["state"][ok])))
        variants[key] = copy
    return report(dev, split, variants, contrasts)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    t = grid()
    f = fields()
    r = t["r"]
    y = d.win.to_numpy()[r]
    g, _ = data()
    pre, raw, book, _ = models(d, h)
    for check in [np.flatnonzero(pre), g["r"], f["r"]]:
        np.testing.assert_array_equal(r, check)
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    wide = np.c_[x, f["state"], f["route"], f["velocity"], f["face"], f["lane"]]
    impact = changes(g)
    k = x.shape[1]
    j = k + impact.shape[2]
    design = np.c_[x, impact[np.arange(len(r)), t["code"]]]
    labels = 3 * np.eye(4)[:, 1:]
    training = np.c_[design, labels[t["state"]]]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, len(dev), split)
        ix = r[use]
        mass = load("breachgrid", split, ix)
        flow = load("breachflow", split, ix)
        ref = load("replyscale", split, ix)
        pred = {key: ref[key] for key in ["pressure", "state"]}
        pred.update(
            {key: np.zeros(len(ix)) for key in ["sets", "full", "product", "separate", "wide", "attack", "direct"]}
        )
        diagnostic = np.zeros(len(ix))
        for it, (a, b) in enumerate(groups):
            test = b[use]
            # Set value without any C4 label
            m = fitlog(design[a], y[a])
            beta = m.coef_[0]
            base = x[b] @ beta[:k] + m.intercept_[0]
            val = expit(base[:, None] + impact[b] @ beta[k:])
            p = mass["pressure"][test]
            pred["sets"][test] = (p * val).sum(1)
            m = fitlog(training[a], y[a])
            beta = m.coef_[0]
            base = x[b] @ beta[:k] + m.intercept_[0]
            delta = impact[b] @ beta[k:j]
            prob = expit(base[:, None, None] + delta[:, :, None] + labels @ beta[j:])
            q = flow["table"][test].astype(float)
            np.testing.assert_allclose((p[:, :, None] * q).sum(1), flow["full"][test], atol=1e-7)
            pred["full"][test] = (p[:, :, None] * q * prob).sum((1, 2))
            pred["attack"][test] = (mass["attack"][test, :, None] * q * prob).sum((1, 2))
            shared = (p[:, :, None] * prob).sum(1)
            pred["product"][test] = (shared * flow["full"][test]).sum(1)
            pred["separate"][test] = (shared * flow["direct"][test]).sum(1)
            diagnostic[test] = m.predict_proba(training[b])[:, 1]
            # Isolate round fitting with and without the rich control set.
            pred["wide"][test] = fitlog(wide[a], y[a]).predict_proba(wide[b])[:, 1]
            m = fitlog(np.c_[x[a], labels[t["state"][a]]], y[a])
            beta = m.coef_[0]
            val = expit((x[b] @ beta[:k] + m.intercept_[0])[:, None] + labels @ beta[k:])
            pred["direct"][test] = (val * flow["direct"][test]).sum(1)
            if it % 25 == 0:
                print(split, it, flush=True)
        assert all(((q > 0) & (q < 1)).all() for q in pred.values())
        np.savez(OUT / f"breachvalue-{split}-local.npz", r=ix, **pred)
        pairs = [("full", key) for key in pred if key != "full"] + [
            ("sets", "pressure"),
            ("sets", "state"),
            ("direct", "state"),
            ("wide", "state"),
        ]
        frame = d.iloc[ix]
        w = weights(frame)
        for name, ref in pairs:
            rows.append(
                dict(task="pre", split=split, model=name, ref=ref, **compare(frame, y[use], pred[ref], pred[name], w))
            )
        rows.append(
            dict(
                task="known_labels",
                split=split,
                model="diagnostic",
                ref="full",
                **compare(frame, y[use], pred["full"], diagnostic, w),
            )
        )
        if split in ("maps", "teams"):
            for row in verdict(dev, split, ix, pred, pairs):
                rows.append(dict(task="all", **row))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "breachvalue.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :8].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
