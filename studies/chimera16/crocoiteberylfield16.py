"""Disjoint follow-up opportunities after removing a hypothetical
victim. Fixed-angle extrapolation only. No future state enters a feature."""

import numpy as np
from crocoiteberylbranch16 import ROOT, build, context, development, edges, fit, g, sample, targets, torch, update
from crocoiteirispersonal16 import degrees, rotate
from crocoiteopalpeek16 import RAY

FILE = ROOT / "crocoiteberylfield-lanes-local.npz"


def lanes(z, s, i, e, mode, rays):
    x = z["x"][s, 8]
    motion = x[:, :, :3] - z["x"][s, 7, :, :3]
    motion[:, :, 2] = 0
    motion *= np.minimum(1, 32 / np.linalg.norm(motion, axis=2, keepdims=True).clip(1))
    p, w = edges()
    a, v = p[e], w[e]
    alive = x[:, :, 5] > 0
    if mode == "wrong":
        perm = rotate(alive)
        v = perm[i, v]
        a = perm[i, a]
    # Candidate follow-ups exclude any edge containing the assumed casualty.
    keep = (v[:, None] != p) & (v[:, None] != w)
    same = p // 5 == a[:, None] // 5
    groups = [
        keep & (w == a[:, None]),
        keep & (p == a[:, None]),
        keep & same & (p != a[:, None]),
        keep & ~same & (w != a[:, None]),
    ]
    if mode == "all":
        groups = [np.ones_like(keep)] * 4
    columns = []
    for k, t in enumerate((1, 2, 4)):
        pose = x.copy()
        pose[:, :, :3] += motion * t * (-1 if mode == "reverse" else 1)
        if mode == "static":
            pose = x
        sight = z["view"][s, 7] if mode == "static" else rays[:, :, :, int(mode == "reverse"), k]
        aim = np.exp(-degrees(pose) / 12) * (pose[:, :, 14, None] <= 0)
        ready = ((0.2 + aim[:, p, w]) * sight[:, p, w])[i]
        for mask in groups:
            columns.append((ready * mask).sum(1))
    return np.column_stack(columns).astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = update(z, targets(z), 32)
    s = b["s"]
    direct, support = build(z, b, make)
    i, e = np.where(b["valid"])
    observed = b["firstedge"][i] == e
    y = b["branch"][i].astype(np.int64)
    clock = np.searchsorted([32, 80, 144], b["lag"][i]).astype(np.int64)
    p, w = edges()
    live = z["x"][s, 8, :, 5] > 0
    team = live.reshape(-1, 2, 5).sum(2)
    reply = team[i, w[e] // 5] > 1
    helper = team[i, p[e] // 5] > 1
    valid = np.stack([np.ones(len(i), bool), reply, reply, reply & helper, reply, reply & helper], 1)
    assert valid[observed, y[observed]].all()
    out = dict(i=i, e=e, s=s)
    fixed = np.c_[context(z, b)[i], p[e] < 5, helper, reply, direct[i, e]].astype("f")
    fixed = np.c_[fixed, support("project")[i, e]]
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        rays = f["out"]
    lookup = {k: lanes(z, s, i, e, k, rays) for k in ("field", "wrong", "static", "reverse", "all")}
    lookup["mute"] = lookup["field"] * 0
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, v in lookup.items():
            if split != "strict" and mode in ("wrong", "reverse"):
                continue
            out[split + "_" + mode] = fit(np.c_[fixed, v], valid, y, clock, tr[:, s[i]] & observed, te[:, s[i]], mode)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
