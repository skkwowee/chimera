"""Separate the decision to engage, casualty side and next outcome.
Swap one conditional distribution at a time without observed futures."""

import numpy as np
import pandas as pd
from crocoitepinchscore16 import FILE, OUT, PRIOR, decode, development, plan, project, sample, score

INDEX = np.array([[1, 3, 4], [2, 5, 6]])


def pieces(v):
    joint = v[:, INDEX]
    first = joint.sum(2)
    total = first.sum(1, keepdims=True)
    gate = np.c_[v[:, 0], v[:, 7], total]
    side = first / total.clip(1e-12)
    follow = joint / first[:, :, None].clip(1e-12)
    return gate, side, follow


def assemble(gate, side, follow):
    v = np.zeros((len(side), 8))
    v[:, 0] = gate[:, 0]
    v[:, 7] = gate[:, 1]
    v[:, INDEX] = gate[:, 2, None, None] * side[:, :, None] * follow
    np.testing.assert_allclose(v.sum(1), 1, atol=1e-5)
    return v


def combine(old, new):
    base = pieces(old)
    alt = pieces(new)

    def mix(w):
        return assemble(*[(1 - k) * a + k * b for k, a, b in zip(w, base, alt, strict=True)])

    return dict(
        old=old,
        new=new,
        quarter=0.75 * old + 0.25 * new,
        mean=(old + new) / 2,
        gate=mix([1, 0, 0]),
        side=mix([0, 1, 0]),
        reply=mix([0, 0, 1]),
        halfside=mix([0, 0.5, 0]),
        halfturn=mix([0, 0.5, 0.5]),
        halfend=mix([0, 0, 0.5]),
        halfstart=mix([0.5, 0.5, 0]),
    )


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(PRIOR) as b:
        groups = plan(z, f)
        y = np.eye(8)[f["path"]]
        for split in ("strict", "teams", "maps"):
            old = decode(b[split + "_both"].astype(float))
            new = project(f[split + "_full"].astype(float), f["feed"])["path"]
            preds = combine(old, new)
            costs = {
                k: np.c_[((v - y) ** 2).sum(1), -np.log((v * y).sum(1).clip(1e-10)), (v[:, 0] - y[:, 0]) ** 2]
                for k, v in preds.items()
            }
            score(rows, d, groups, split, "mix", costs, ["path", "log", "quiet"], "old")
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchmix.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
