"""Add shared heading summaries at fixed combat path probabilities.
Estimate how strongly defenders and attackers face the same exit."""

import numpy as np
from crocoitejasperprice16 import PRIOR, fields, inputs, run
from crocoitemarblesite16 import PATH, ROOT, ROUTE, development, g, sample, tilt, torch

FILE = ROOT / "crocoitemarbleprice-local.npz"


def design(z, f, dirs, mode):
    v = inputs(z, f, "still")
    u = v[:, :28].reshape(len(v), 2, 14)
    x = np.c_[f["state"], u.sum(1), abs(u[:, 0] - u[:, 1]), v[:, 28:]]
    h = tilt(z, f["s"], f, dirs, mode)
    a = h[:, 1] - h[:, 0]
    t, c = a[:, [1, 6]], a[:, [3, 8]]
    d = f["dist"][:, 10:20, :, 0]
    near = np.exp(-d / 900) * f["live"][:, :, None]
    bias = near[:, :, 1] - near[:, :, 0]
    carrier = (bias * f["held"][:, :, 0]).sum(1)[:, None]
    ts = bias[:, :5].sum(1)[:, None]
    cs = bias[:, 5:].sum(1)[:, None]
    orient = np.c_[t * c, t * cs, c * ts, carrier * c, carrier * t, ts * t, cs * c]
    if mode == "simple":
        orient *= 0
    return np.c_[x, h.sum(1), abs(a), orient]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f, np.load(PATH) as path, np.load(PRIOR) as bank:
        s = f["s"]
        for a in (path, bank):
            np.testing.assert_array_equal(s, a["s"])
        delta, terminal = fields(f)
        out = dict(s=s)
        dirs = path["direction"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("base", "face", "walk", "view", "wrongview", "wrongwalk", "line", "simple"):
                state = design(z, f, dirs, mode)
                joint = mode in ("base", "face", "walk", "view")
                result = run(state, delta, f["y"][:, 3:], f["path"], tr[:, s], te[:, s], bank[split], terminal, joint)
                out[split + "_" + mode] = result[:, 0]
                if joint:
                    out[split + "_" + mode + "plant"] = result[:, 2]
                    out[split + "_" + mode + "direct"] = result[:, 3]
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
