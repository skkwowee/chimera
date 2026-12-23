"""Competing return kills. At most one of four survivors can kill
the opening killer. Split by response time and compare unlinked risks."""

import numpy as np
from crocoitehambergiteroute16 import FILE as ROUTE
from crocoitehambergiteroute16 import LOCAL, ROOT, development, features, g, sample, torch
from crocoitekyanitenet16 import fit

FILE = ROOT / "crocoitekornerupinechain-local.npz"
from crocoiteazuriteduel16 import degrees, rotate


def cover(z, a):
    s = a["s"]
    q, u, k = a["q"], a["u"], a["killer"]
    other = rotate(z["x"][s, 8, :, 5] > 0)[q, u]
    group = np.arange(10) // 5 == k[:, None] // 5
    allies = group & (np.arange(10) != k[:, None])

    def design(mode):
        cols = []
        for j in (4, 6, 8):
            x = z["x"][s, j]
            target = other if mode == "wrong" else u
            watch = degrees(x)[q, :, target]
            line = z["view"][s[q], j - 1, :, target]
            valid = allies & (x[q, :, 14] <= 0)
            gap = np.linalg.norm(x[q, :, :3] - x[q, target, None, :3], axis=2)
            close = np.exp(-gap / 700) * valid
            aim = np.exp(-watch / 15) * valid
            seen = valid & line & (watch <= 45)
            cols.extend(
                [
                    close.max(1),
                    aim.max(1),
                    (line & valid).sum(1),
                    seen.sum(1),
                    (aim * line).max(1),
                    (aim * close).max(1),
                ]
            )
        extra = np.column_stack(cols)
        if mode == "zero":
            extra *= 0
        return extra

    return design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as f, np.load(ROUTE) as b:
        y, make, _ = features(z, f)
        geo = cover(z, f)
        np.testing.assert_array_equal(y, b["y"])
        s = f["s"]
        a = dict(s=s, q=f["q"], u=f["u"])
    early = y[:, 3]
    late = y[:, 11]
    safe = y[:, 4]
    target = np.c_[early * safe, early * (1 - safe), late * safe, late * (1 - safe)].reshape(-1, 4, 4)
    print(target.sum((0, 1)), flush=True)
    np.testing.assert_array_equal(target.sum(2).ravel(), y[:, 1])
    assert (target.sum((1, 2)) <= 1).all()
    a["y"] = target
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("cover", "zero", "wrong", "simple", "time", "safe", "binary"):
            x = np.c_[make("solo"), geo(mode)].astype("f").reshape(len(s), 4, -1)
            label = target
            if mode == "simple":
                label = target.sum(2, keepdims=True)
            if mode == "time":
                label = target.reshape(-1, 4, 2, 2).sum(3)
            if mode == "safe":
                label = target.reshape(-1, 4, 2, 2).sum(2)
            a[split + "_" + mode] = fit(x, label, tr[:, s], te[:, s], 761, mode == "binary")
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
