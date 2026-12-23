"""Forecast winner given expected combat paths and forward lane strength.
Every lane is anchored at the decision. Opponent positions and projected
teammate crossfire are for spectator analysis only."""

import numpy as np
from crocoitejasperprice16 import PRIOR, fields, inputs, run
from crocoiteonyxfield16 import FILE as FIELD
from crocoiteonyxfield16 import ROOT, ROUTE, development, eye, sample
from crocoiteonyxnet16 import g, rotate, torch

FILE = ROOT / "crocoiteonyxprice-local.npz"


def axes(z, f, a, mode):
    s = f["s"]
    live = f["live"]
    x = z["x"][s, 8]
    gap = np.linalg.norm(a["lane"][:, :, None] - eye(x)[:, None], axis=3)
    angle = a["angle"]
    view = a["wall"] if mode == "clear" else a["line"]
    if mode == "wrong":
        angle = np.take_along_axis(angle, rotate(live)[:, None, :], axis=2)
    if mode == "range":
        view = np.broadcast_to(live[:, None, :], view.shape) & a["valid"][:, :, None]
    aligned = np.exp((angle - 1) * 4) * (x[:, None, :, 14] <= 0)
    if mode in ("range", "static"):
        aligned = np.ones_like(aligned)
    local = np.exp(-gap / 1000)
    weight = view * aligned
    slot = np.arange(10)
    same = slot[:, None] // 5 == slot // 5
    ally = same & ~np.eye(10, dtype=bool)
    back = (weight * ally).sum(2)
    rival = (weight * ~same).sum(2)
    support = (weight * ally * local).max(2)
    enemy = (weight * ~same * local).max(2)
    self_ = weight.diagonal(axis1=1, axis2=2)
    close = (view * ~same * local).max(2)
    own = np.exp(-f["dist"][:, 10:20, :, 0].min(2) / 850)
    if mode == "solo":
        back *= 0
        support *= 0
    width = self_ / (1 + back)
    pressure = rival / (1 + back)
    fight = self_ * enemy
    features = np.stack(
        [
            a["valid"],
            self_,
            width,
            back,
            support,
            rival,
            enemy,
            close,
            fight,
            pressure,
            pressure * own,
            fight * support,
            own * width,
        ],
        2,
    )
    features *= live[:, :, None]
    if mode == "base":
        features *= 0
    return features[:, :5].sum(1) - features[:, 5:].sum(1)


def state(z, f):
    v = inputs(z, f, "still")
    u = v[:, :28].reshape(len(v), 2, 14)
    return np.c_[f["state"], u.sum(1), abs(u[:, 0] - u[:, 1]), v[:, 28:]]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(FIELD) as a, np.load(PRIOR) as bank:
        s = f["s"]
        for h in (a, bank):
            np.testing.assert_array_equal(s, h["s"])
        delta, terminal = fields(f)
        out = dict(s=s)
        x = state(z, f)
        design = {
            mode: np.c_[x, axes(z, f, a, mode)]
            for mode in ("base", "full", "clear", "solo", "wrong", "static", "range")
        }
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode, mat in design.items():
                joint = mode in ("base", "full", "static")
                result = run(mat, delta, f["y"][:, 3:], f["path"], tr[:, s], te[:, s], bank[split], terminal, joint)
                out[split + "_" + mode] = result[:, 0]
                if joint:
                    out[split + "_" + mode + "plant"] = result[:, 2]
                    out[split + "_" + mode + "direct"] = result[:, 3]
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
