"""Compare navigation and direct distances as a team regroups over five seconds."""

import numpy as np
from partnerpath15 import geometry
from regroup15 import main
from revision15 import windows


def blocks(d, h):
    from features14 import development

    _, _, r, _ = development()
    prev, groups = windows(d, h)
    route = geometry(d, h, r)[:, 0]
    pos = h[:, -1, :, :3]
    direct = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    same = np.arange(10) // 5
    same = same[:, None] == same[None]

    def summary(x):
        return np.column_stack([x.mean(2), x.min(2), x.max(2)])

    def fields(gap):
        near = np.exp(-gap / 650)
        support = (near * (same & ~np.eye(10, dtype=bool))).sum(-1) / 4
        opponent = (near * ~same).max(-1)
        return [v.reshape(-1, 2, 5) for v in (support, opponent)]

    def delta(v):
        return v - v[np.where(prev >= 0, prev, np.arange(len(d)))]

    sd, od = fields(direct)
    sr, orr = fields(route)
    assert np.all(sr <= sd + 1e-5) and np.all(orr <= od + 1e-5)
    assert groups["ten"].any()
    direct_features = np.column_stack([summary(v) for v in (sd, od, delta(sd), delta(od), sd * od, delta(sd) * od)])
    static = np.c_[summary(sr), summary(orr)]
    change = np.c_[summary(delta(sr)), summary(delta(orr))]

    def link(p):
        return np.c_[summary(sr * p), summary(delta(sr) * p)]

    return direct_features, static, change, link(orr), link(np.roll(orr, 1, axis=2))


if __name__ == "__main__":
    main(blocks, "pathvalue")
