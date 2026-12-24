"""Estimate two-second scheduled branch values with possible rolling returns."""

import numpy as np
from crocoiteeuclasesergegrid16 import read, store, weave
from crocoiteeuclaseweaverace16 import data, expit, fit, folds
from crocoiteeuclaseweftinfluence16 import forecasts


def designs(f):
    v = f["scarce"]
    yield "scarce", v
    yield "access", np.dstack([v, f["access"]])
    yield "wrong", np.dstack([v, f["other"]])
    base = np.dstack([v, f["resources"]])
    yield "equip", base
    for tag in ["access", "other", "near"]:
        yield "joint" + tag, np.dstack([base, f[tag]])


def prices(h, a, tr, te, trade):
    y = h["win"]
    r = h["r"]
    n = int(h["size"])
    rows = np.arange(len(y))
    victim = h["victim"]
    actor = h["actor"]
    first = h["yes"]
    returned = (h["reply"] <= 128) & trade
    sign = np.where(victim < 5, 1.0, -1.0)
    branch = np.c_[
        sign * first, -sign * returned, first[:, None] * a[rows, victim] + returned[:, None] * a[rows, actor]
    ]
    w = tr / np.bincount(r)[r]
    w *= 500 / w.sum(1, keepdims=True)
    x = h["rich"]
    coef = fit(np.c_[x, branch], y, w, 3)[te[:n]]
    off = 1 + x.shape[1]
    base = coef[:, 0] + (coef[:, 1:off] * x[:n]).sum(1)
    item = np.einsum("ijk,ik->ij", a[:n], coef[:, off + 2 :])
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    return base, item + coef[:, off, None] * sign, item + coef[:, off + 1, None] * sign


def integrate(h, q, joint, br):
    base, first, reply = br
    i, u, v = [h[key][: len(q)] for key in ["i", "u", "v"]]
    hit = base[i] + first[i, v]
    p = expit(base)
    gain = q * (expit(hit) - p[i]) + joint * (expit(hit + reply[i, u]) - expit(hit))
    return p + np.bincount(i, gain, minlength=len(p))


def main():
    b, _, src, *_ = data()
    h = read("data", weave)
    f = read("grid", store)
    z = read("law", weave)
    ref = read("race", weave)
    n = int(h["size"])
    out = dict(y=h["win"][:n])
    for k, _, new in forecasts(b, src):
        out[k + "warp"] = new
    for k, tr, te in folds(b, h["src"]):
        q = z[k + "rollingpairmass"].sum(1)
        joint = z[k + "rollingjoint"].sum(1)
        assert (joint <= q + 1e-10).all()
        np.testing.assert_allclose(np.bincount(h["i"][: len(q)], q, minlength=n), ref[k + "nowfirst"])
        out[k + "direct"] = ref[k + "basewin"]
        for tag, a in designs(f):
            for trade in [False, True]:
                br = prices(h, a, tr, te, trade)
                name = k + tag + ("reply" if trade else "first")
                out[name] = integrate(h, q, joint if trade else 0, br)
                if trade:
                    out[name + "blend"] = (out[k + "warp"] + 0.5 * (out[name] - out[k + "direct"])).clip(0.001, 0.999)
        print(k, flush=True)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
