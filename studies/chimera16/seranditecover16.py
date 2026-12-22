"""Serandite. Does another player already cover the duel?
Derive two directed channels per pair from the six projected lines.
A pressure proxy combines current aim, projected openings and estimated
gun readiness. Sum all other allies' pressure on the same rival and
the rival's pressure on those allies. Compare peak overlap, earlier
coverage, later coverage and rotated targets. No outcomes as inputs.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from crocidolitevalue16 import rotate
from seranditenet16 import ROOT, development, equipment, fit, g, labels, prepare, tensor, torch

FILE = ROOT / "seranditecover-pressure-local.npz"


def support(inputs, z):
    base = equipment(inputs, z)("ready")
    x = base.view(-1, 5, 5, 78)
    live = (x[:, :, :, 0] > 0).unsqueeze(-1)
    ab = (x[:, :, :, 54:60] + x[:, :, :, 33:34]) * live
    ba = (x[:, :, :, 60:66] + x[:, :, :, 40:41]) * live
    for path in (ab, ba):
        assert ((path == 0) | (path == 1)).all()
    step = tensor(np.array([0, 4, 8, 16, 32, 64], "f"))

    def pressure(q, line, i, j):
        ready = torch.minimum(q[..., i + 5 : i + 6] * torch.exp(step / 10), q[..., i + 4 : i + 5])
        return line * (0.2 + 0.8 * q[..., j : j + 1]) * ready

    f = pressure(x, ab, 66, 30)
    b = pressure(x, ba, 72, 37)
    peer = tensor(rotate(z["live"]))

    def one(p, q, r, s, other, mode):
        # [reading, source, rival, horizon]. Exclude the focal source.
        if mode == "lines":
            p, q = r, s
        cover = p.sum(1, keepdim=True) - p
        threat = q.sum(1, keepdim=True) - q
        if mode == "wrong":
            idx = other[:, None, :, None].expand_as(cover)
            cover, threat = cover.gather(2, idx), threat.gather(2, idx)

        def pool(w):
            if mode == "before":
                w = w.cummax(-1).values
            if mode == "after":
                w = w.flip(-1).cummax(-1).values.flip(-1)
            return w

        items = [p, q, pool(cover) * r, pool(cover) * q, pool(threat) * r, pool(threat) * q]
        return torch.stack([a for v in items for a in (v.mean(-1), v.amax(-1))], -1)

    def make(mode):
        left = one(f, b, ab, ba, peer[:, 5:] - 5, mode)
        right = one(*(v.transpose(1, 2) for v in (b, f, ba, ab)), peer[:, :5], mode).transpose(1, 2)
        if mode == "blind":
            left.zero_()
            right.zero_()
        if mode == "pair":
            left[..., 4:] = 0
            right[..., 4:] = 0
        return torch.cat([x, left * live, right * live], -1).flatten(1, 2)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = support(inputs, z)
    first, dead = labels(z)
    y = tensor(z["labels"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blind", "pair", "joint", "before", "after", "lines", "wrong"):
            if split != "strict" and name in ("wrong", "after", "lines"):
                continue
            x = make(name)
            p = np.mean([fit(x, y, tensor(first), tr, te, seed, "chain") for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=1e-6)
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, :11] - np.eye(11)[first]) ** 2).sum(1).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
