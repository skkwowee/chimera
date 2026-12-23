"""Retrospective diagnostics conditioned on an observed first kill. Never online inputs."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import score, units
from crocoiteeuclasefoamanswer16 import ALLOW, MODES, ROLE, SPLITS, clock, data, inputs, load, store
from crocoiteeuclasefoamtime16 import OUT


def main():
    b, z, d, _ = load()
    ids, rr = np.unique(z["r"][b["s"]], return_inverse=True)
    f = data()
    r, j = np.where(f["y"] & f["keep"][:, None])
    t = (f["times"][r, 0] - 1) // 32
    y = f["follow"][r]
    reply = ROLE[j, :, 0]
    groups = units(dict(r=ids), rr[r], dict(first=t >= 0))
    rows = []
    with np.load(store("time")) as tm, np.load(store("answer")) as fit:
        for split in SPLITS:
            vals = {}
            fold = b[split + "_te"].argmax(0)[r]
            for name in ("flat", "action", "response"):
                a = tm[split + "_" + name][r, j]
                delta = a - (t[:, None] == np.arange(6))
                vals[name] = np.c_[(delta**2).sum(1), (delta.cumsum(1) ** 2).sum(1), delta[:, 0] ** 2]
            for ref in ("flat", "action"):
                score(rows, d, groups, split, "timing", vals, ["bin", "rank", "early"], ref)
            vals = {}
            for name in MODES:
                x = inputs(f, r, j, name)
                w = fit[split + "_" + name][fold]
                a = np.einsum("ijk,ik->ij", x, w[:, : x.shape[2]])
                if name != "constant":
                    a += (w[:, -6:-3] * clock(t)).sum(1, keepdims=True) + clock(t)[:, :1] * np.einsum(
                        "ijk,ik->ij", ROLE[j, :, :3], w[:, -3:]
                    )
                p = np.exp(a) * (f["mask"][r] & ALLOW[j])
                p /= 1 + p.sum(1, keepdims=True)
                delta = p - y
                ret = delta * reply
                vals[name] = np.c_[
                    (delta**2).sum(1) + delta.sum(1) ** 2,
                    delta.sum(1) ** 2,
                    ret.sum(1) ** 2,
                    (ret**2).sum(1) + ret.sum(1) ** 2,
                ]
            for ref in ("constant", "clock", "sight", "helper"):
                score(rows, d, groups, split, "given", vals, ["pair", "second", "reply", "responder"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamcond.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
