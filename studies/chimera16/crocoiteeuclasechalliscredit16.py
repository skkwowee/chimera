"""Sensitivity to freezing only one living player's view at minus 32 ticks."""

import numpy as np
from crocoiteeuclasechallisbase16 import data, folds, read, store, weave
from crocoiteeuclasechallisdrift16 import expit, log, update
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclasesergegrid16 import heddle
from crocoiteeuclasespoolfield16 import hits


def fields(a, g, n):
    live = g["live"][:n]
    ids = np.arange(10)
    x = a["x"][:n]
    pos = x[:, -1, :, 2:5].copy()
    eye = pos.copy()
    eye[:, :, 2] += 64 - 18 * x[:, -1, :, 7]
    pos[:, :, 2] += 45 - 14 * x[:, -1, :, 7]
    delta = pos[:, None] - eye[:, :, None]
    legal = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    clear = legal & a["wall0"][:n] & ~a["smoke0"][:n]
    near = np.exp(-np.linalg.norm(delta, axis=3) / 650)

    def focus(end):
        angle = project(axis(x[:, end])[:, :, None], unit(delta))
        return np.exp(-angle / 15) * (1 - a["flash0"][:n, :, None] / 2).clip(0, 1) * legal

    now, old = focus(-1), focus(0)

    def net(p):
        v = p.max(2)
        return v[:, :5].max(1) - v[:, 5:].max(1)

    for j in range(-1, 10):
        z = np.where((ids == j)[None, :, None], old, now)
        sight = clear * z
        yield np.c_[net(near * z), net(sight), net(sight * (1 - sight.transpose(0, 2, 1)))]


def main():
    b, *_ = data()
    a = read("data", weave)
    n = int(a["size"])
    r = a["r"]
    g = read("grid", heddle)
    z = read("grid", store)
    f = read("edges", store)
    ref = read("shift", store)
    x = np.c_[f["motion"], f["now"]]
    variants = np.stack(list(fields(a, g, n)), 1)
    np.testing.assert_allclose(variants[:, 0], f["now"][:n], atol=1e-6)
    i, j, u = [a[k] for k in ["i", "u", "v"]]
    keep = i < n
    i, j, u = i[keep], j[keep], u[keep]
    before, delay = hits(a, i, j, u)
    sent = np.full((n, 10), 9999)
    np.minimum.at(sent, (i, j), delay)
    recent = np.zeros(n, bool)
    recent[i[before]] = True
    out = dict(sent=sent, recent=recent)
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        teacher = z[k + "teacher"]
        goal = np.where(z["ok"][:, 0], teacher[:, z["row"][:, 0]], a["win"])
        coef = update(x[: len(r)], log(teacher), goal, w, 25)[te[:n]]
        base = log(ref[k + "direct"][:n, 0]) + coef[:, 0] + (coef[:, 1:4] * x[:n, :3]).sum(1)
        p = expit(base[:, None] + (variants * coef[:, None, 4:]).sum(2))
        np.testing.assert_allclose(p[:, 0], ref[k + "now"][:n, 0], atol=1e-6)
        out[k + "swing"] = p[:, :1] - p[:, 1:]
    np.savez(store("credit"), **out)


if __name__ == "__main__":
    main()
