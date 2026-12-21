"""Marginalize the five-second movement and casualty outcomes before scoring wins.

A group approach (two Ts) and a responding movement (one CT) need not
occur in that order. Use the four-way predictive probabilities in
commitjoint16. Predict the sign of manpower change in five seconds with
and without those movement labels in training. At test integrate over
all allowed branches. No realized future selects a held prediction.
Direct and integrated winner fits share all cutoff features. The frozen
half-step travel blend is an additional benchmark on all core snapshots.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data, fitlog, labels, summarize
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from leanforce16 import models
from pressmatch16 import compare
from scipy.special import expit, logit


def conditional(x, y, a, b, code, opts):
    reg = fitlog(np.c_[x[a], opts[code[a]]], y[a], 0.04)
    k = x.shape[1]
    return expit((x[b] @ reg.coef_[0, :k] + reg.intercept_[0])[:, None] + opts @ reg.coef_[0, k:])


def states(d, h):
    g, t = data()
    pre, state, book, _ = models(d, h)
    r = t["r"]
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    motion = summarize(g)[0]["full"]
    base = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    x = np.c_[base, motion]
    event = labels(t) @ np.array([1, 2])
    net = np.sign(t["net"]).astype(int) + 1
    count = g["live"].reshape(len(r), 2, 5).sum(2)
    return r, base, x, event, net, count


def forecast(d, n, split, data):
    r, base, x, event, net, count = data
    y = d.win.to_numpy()[r]
    use = (r >= n) == (split == "extra")
    probs = {}
    with np.load(OUT / f"commitjoint-{split}-local.npz") as z:
        np.testing.assert_array_equal(r[use], z["r"])
        for key in ("full", "motion", "separate", "players"):
            probs[key] = np.zeros((len(r), 4))
            probs[key][use] = z[key]
    pred = {}
    seen = np.zeros(len(r), bool)
    opts = 3 * np.eye(4)
    delta = 3 * np.eye(3)
    branches = np.c_[np.repeat(opts, 3, axis=0), np.tile(delta, (4, 1))]
    for a, b in sets(d, n, r, split):
        assert not seen[b].any()
        seen[b] = True

        def store(k, v, b=b):
            pred.setdefault(k, np.zeros(len(r)))[b] = v

        store("state", fitlog(base[a], y[a]).predict_proba(base[b])[:, 1])
        store("direct", fitlog(x[a], y[a]).predict_proba(x[b])[:, 1])
        win = conditional(x, y, a, b, event, opts)
        full = probs["full"][b]
        store("wave", (full * win).sum(1))
        value = conditional(x, y, a, b, 3 * event + net, branches).reshape(-1, 4, 3)
        occ = conditional(x, net != 1, a, b, event, opts)
        plus = conditional(x, net == 2, a & (net != 1), b, event, opts)
        mass = np.stack([occ * (1 - plus), 1 - occ, occ * plus], 2)
        # A moving survivor cannot also be a casualty during this interval.
        mass[:, :, 0] *= count[b, :1] > np.array([0, 2, 0, 2])
        mass[:, :, 2] *= count[b, 1:] > np.array([0, 0, 1, 1])
        mass /= mass.sum(2, keepdims=True)
        expected = (value * mass).sum(2)
        for key, p in probs.items():
            store(key, (p[b] * expected).sum(1))
        occ0 = fitlog(x[a], net[a] != 1).predict_proba(x[b])[:, 1]
        alive = a & (net != 1)
        pos0 = fitlog(x[alive], net[alive] == 2).predict_proba(x[b])[:, 1]
        marginal = np.c_[occ0 * (1 - pos0), 1 - occ0, occ0 * pos0]
        win0 = conditional(x, y, a, b, net, delta)
        store("margin", (marginal * win0).sum(1))
    np.testing.assert_array_equal(seen, use)
    return r[use], {k: v[use] for k, v in pred.items()}


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    package = states(d, h)
    rows = []
    for split in ("maps", "teams", "extra"):
        r, bank = forecast(d, n, split, package)
        df = d.iloc[r]
        y = df.win.to_numpy()
        w = weights(df)
        controls = [("direct", "state"), ("wave", "direct"), ("margin", "direct")] + [
            ("full", k) for k in ("state", "direct", "wave", "margin", "motion", "separate", "players")
        ]
        for k, ctrl in controls:
            rows.append(dict(task="pre", split=split, model=k, ref=ctrl, **compare(df, y, bank[ctrl], bank[k], w)))
        if split != "extra":
            with np.load(OUT / f"leanforce-{split}-local.npz") as z:
                p = z["base"].copy()
                m = (p > 0) & (p < 1)
                p[m] = expit(0.5 * (logit(z["count"][m]) + logit(z["skilled"][m])))
            test = dict(blend=p)
            mass = weights(dev) @ ((p - dev.win.to_numpy()) ** 2)
            np.testing.assert_allclose(
                mass, {"maps": 0.1486256880772483, "teams": 0.14704053015730417}[split], atol=1e-10, rtol=0
            )
            for k, ctrl in [
                ("direct", "state"),
                ("full", "state"),
                ("wave", "direct"),
                ("margin", "direct"),
                ("full", "direct"),
            ]:
                target = p.copy()
                u = m[r]
                shift = logit(bank[k][u]) - logit(bank[ctrl][u])
                target[r[u]] = expit(logit(p[r[u]]) + 0.5 * shift)
                test[k + "_vs_" + ctrl] = target
            for v in report(dev, split, test, [(k, "blend") for k in test if k != "blend"]):
                rows.append(dict(task="all", **v))
        print(split, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "commitvalue.csv", index=False)
    print(result.query("task=='all'").iloc[:, :10].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
