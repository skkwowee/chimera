"""Conditional logit, with a separate no-response model. Compare eligible
training only with full-support transfer. Keep prediction support fixed."""

import numpy as np
import pandas as pd
from crocoitewhonet16 import FILE as NET
from crocoitewhonet16 import development, g, layout, sample
from crocoitewhoscore16 import compare, curves, m
from crocoitewhospace16 import geometry
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


def solve(x, ok, mass, conditional, penalty):
    keep = (mass.sum(1) > 0) & (ok.sum(1) > 1) if conditional else ok.any(1)
    a = x[keep]
    valid = ok[keep]
    y = mass[keep]
    if not conditional:
        a = np.concatenate([a, np.zeros_like(a[:, :1])], 1)
        valid = np.c_[valid, np.ones(len(a), bool)]
        y = np.c_[y, 1 - y.sum(1)]
    mat = a.reshape(-1, a.shape[-1])

    def evaluate(beta):
        s = np.where(valid, (mat @ beta).reshape(y.shape), -1000)
        loss = (logsumexp(s, axis=1) - (s * y).sum(1)).sum() + 0.5 * penalty * (beta @ beta)
        return loss, mat.T @ (softmax(s, axis=1) - y).ravel() + penalty * beta

    result = minimize(evaluate, np.zeros(a.shape[-1]), jac=True, method="L-BFGS-B", options=dict(maxiter=100))
    assert result.success, result.message
    return result.x


def forecast(x, pos, group, ids, cv, actual, visible, penalty=120):
    ok, mass, _ = actual
    out = np.zeros((len(ids), 5))
    joint = out.copy()
    for tr, te in zip(*cv, strict=True):
        selected = tr[group] & ok[pos >= 0]
        _, st = m.transform(x, selected)
        a = st(x)[pos.clip(0)]
        t = te[ids]
        test = ids[t]
        for conditional in (False, True):
            beta = solve(a[tr], ok[tr], mass[tr], conditional, penalty)
            v = np.where(visible[test], a[test] @ beta, -1000)
            if conditional:
                out[t, :4] = softmax(v, axis=1)
            else:
                joint[t, :4] = softmax(v, axis=1)
                joint[t, 4] = out[t, 4] = 1 - softmax(np.c_[v, np.zeros(len(v))], axis=1)[:, 4]
    return out, joint


def main():
    d = development()[0]
    z = sample()
    b, r, u, xx, w, slot, take, unique, pos, group, ids, pack, masks = layout(z)
    vis, y, _ = pack(masks["opening"])
    make, _, _ = geometry(z, w, slot, pos, group, xx)
    rows = []
    with np.load(NET) as net:
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            ps = {"net": curves(net, b, split)["full"]}
            for name in ("full", "hidden", "zero", "swap", "still", "clear", "space", "solo", "reverse", "old"):
                if split != "strict" and name in ("solo", "reverse", "old", "space"):
                    continue
                x = make(name)
                actual = pack(masks["hidden" if name == "hidden" else "all"])
                ps[name], ps[name + "_joint"] = forecast(
                    x, pos, group, ids, (tr[:, unique], te[:, unique]), actual, vis
                )
            compare(rows, d, b, r, split, vis[ids], y[ids], ps, "full")
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitewholine.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
