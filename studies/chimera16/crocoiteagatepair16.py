"""Predict joint or factored loss and named teammate access.
Forecasts at +32, first checkpoint +64, second +128."""

import numpy as np
from crocoiteagatenet16 import FILE as NET
from crocoiteagatenet16 import ROLL, ROOT, development, fit, g, sample, torch
from crocoiteonyxnet16 import FILE as OWNER
from crocoiteonyxnet16 import RAY, cosine, eye
from crocoiteonyxpair16 import FILE as PAIR

FILE = ROOT / "crocoiteagatepair-local.npz"
NAMES = ["near", "cover", "late", "backup", "both", "either", "drop", "take", "return"]


def build(z, a, b, r, o):
    i = b["i"]
    u = b["u"]
    s = b["s"]
    q = b["q"][i]
    w = b["w"][i]
    access = a["truth"][i, u, 3]
    left = ~a["truth"][i, w, 3]
    take = access & left
    late = b["y"][:, 2] > 0
    y = np.c_[take, access, late, b["y"][:, 0], take & late, take | late, left, b["y"][:, 3], take & ~late].astype("f")
    out = dict(s=s, i=i, u=u, q=b["q"], w=b["w"], y=y, initial=b["ready"], backup=b["backup"])
    point = o["lane"][i]
    proj = a["projection"]
    x = z["x"][s, 8]

    def person(slot):
        now = x[q, slot]
        gap = np.linalg.norm(eye(now) - point, axis=1)
        line = r["line"][:, 0][q, w, slot]
        angle = r["angle"][:, 0][q, w, slot]
        ready = line & (angle >= np.cos(np.pi / 4)) & (now[:, 14] <= 0)
        history = []
        for j in (4, 6, 7):
            old = z["x"][s[q], j, slot]
            history.extend(
                [
                    cosine(old, point),
                    np.linalg.norm(eye(old) - point, axis=1) - gap,
                    np.linalg.norm(eye(old) - eye(now), axis=1),
                ]
            )
        return np.c_[
            gap,
            np.exp(-gap / 500),
            line,
            r["wall"][:, 0][q, w, slot],
            angle,
            ready,
            now[:, 14] > 0,
            now[:, 10:12],
            np.column_stack(history),
        ]

    anchor = person(w)
    mate = person(u)

    def extra(slot, mode):
        j = 1 if mode == "reverse" else 0
        view, dot, gaze = proj[i, slot, j].transpose(2, 0, 1)
        if mode == "fixed":
            gaze = dot
        return np.c_[view, dot, gaze, view * (gaze >= np.cos(np.pi / 4))] * (mode != "base")

    def design(mode):
        partner = extra(u, mode)
        own = extra(w, mode)
        if mode == "solo":
            own *= 0
        if mode == "self":
            partner *= 0
        return np.c_[w < 5, anchor, mate, own, partner].astype("f")

    return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROLL) as a, np.load(PAIR) as b, np.load(RAY) as r, np.load(OWNER) as o, np.load(NET) as net:
        for v in (b, r, o, net):
            np.testing.assert_array_equal(v["s"], a["s"])
        for k in ("q", "w"):
            np.testing.assert_array_equal(b[k], a[k])
        out, design = build(z, a, b, r, o)
        np.testing.assert_array_equal(np.bincount(out["i"], weights=out["y"][:, 0]) > 0, net["y"][:, 2])
        s = out["s"][out["q"][out["i"]]]
        print(out["y"].sum(0), flush=True)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "base", "solo", "self", "fixed", "reverse"):
                x = design(mode)
                out[split + "_" + mode] = fit(x, out["y"], tr[:, s], te[:, s], 541, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
