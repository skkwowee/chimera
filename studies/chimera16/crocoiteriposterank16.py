"""Calibrated distance and pose baselines conditional on a rapid trade
and the observed first pair. Explanatory only, not a live forecast."""

import numpy as np
import pandas as pd
from crocoitebearingnet16 import CACHE, degrees, events
from crocoitepinchscore16 import OUT, edges, score, units
from crocoiteripostetrade16 import FILE, development, g, sample
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def rank(x, ok, slot, tr, te):
    result = np.zeros(ok.shape)
    for a, b in zip(tr, te, strict=True):
        mean = x[a][ok[a]].mean(0)
        scale = x[a][ok[a]].std(0).clip(0.05)
        v = ((x - mean) / scale).clip(-5, 5)
        label = np.eye(5)[slot[a]]
        rows = v[a]

        def objective(beta, rows=rows, label=label, valid=ok[a]):
            logits = rows @ beta - 1000 * (~valid)
            value = logsumexp(logits, axis=1).sum() - (logits * label).sum() + 5 * (beta @ beta)
            grad = ((softmax(logits, axis=1) - label)[:, :, None] * rows).sum((0, 1)) + 10 * beta
            return value, grad

        opt = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
        assert opt.success
        result[b] = softmax(v[b] @ opt.x - 1000 * (~ok[b]), axis=1)
    np.testing.assert_allclose(result.sum(1), 1)
    return result


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(CACHE) as cache:
        j = np.flatnonzero(f["branch"] == 1)
        s = f["s"][j]
        slot = f["trader"][j]
        ep, ew = edges()
        e = f["firstedge"][j]
        p = ep[e, None]
        w = ew[e, None]
        who = w // 5 * 5 + np.arange(5)
        x = z["x"][s, 4]
        i = np.arange(len(s))[:, None]
        ok = (x[i, who, 5] > 0) & (who != w)
        gap = cache["direct"][j[:, None], who, p]
        route = cache["route"][j[:, None], who, p]
        partner = cache["route"][j[:, None], who, w]
        angle = degrees(x)
        look = np.exp(-angle[i, who, p] / 15)
        back = np.exp(-angle[i, p, who] / 15)
        line = z["view"][s[:, None], 3, who, p]
        clock = (z["r"][s, None].astype(np.int64) * 100 + who) * 10**7 + z["t"][s, None]
        count = events(z)
        noise = np.stack([count(k, -16, 0, clock) for k in ("shot", "step", "give", "take")], 2)
        dist = np.stack(
            [np.log1p(gap), np.exp(-gap / 500), np.log1p(route), np.exp(-route / 500), np.exp(-partner / 500)], 2
        )
        pose = np.stack([look, back, line, line * look, x[i, who, 5] / 100, x[i, who, 14] > 0], 2)
        ids, r = np.unique(z["r"][s], return_inverse=True)
        plan = units(dict(r=ids), r, dict(choice=ok.sum(1) > 1))
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            ref = f[split + "_transfer"][j, 352:].reshape(-1, 50, 5)[np.arange(len(j)), e].astype(float)
            pred = dict(transfer=ref / ref.sum(1, keepdims=True))
            for k, v in dict(
                distance=dist, pose=np.concatenate([dist, pose], 2), cues=np.concatenate([dist, pose, noise], 2)
            ).items():
                pred[k] = rank(v, ok, slot, tr[:, s], te[:, s])
            costs = {
                k: np.c_[
                    ((v - np.eye(5)[slot]) ** 2).sum(1),
                    v.argmax(1) != slot,
                    -np.log(v[np.arange(len(s)), slot].clip(1e-10)),
                ]
                for k, v in pred.items()
            }
            score(rows, d, plan, split, "rank", costs, ["player", "error", "log"], "transfer")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteriposterank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
