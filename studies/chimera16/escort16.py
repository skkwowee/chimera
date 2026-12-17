"""Measure carrier-specific group motion over consecutive one-second intervals."""

import numpy as np


def escort(h, reverse=False):
    live = h[:, -1, :, 5] > 0
    p = h[:, [-5, -3, -1], :, :3]
    v = np.diff(p, axis=1)
    delta = p[:, 1, :5, None] - p[:, 1, None]
    d = np.linalg.norm(delta, axis=-1)
    axis = delta / d.clip(min=1)[..., None]
    lead, follow = (1, 0) if reverse else (0, 1)
    c = v[:, lead, :5, None]
    other = v[:, follow, None]
    same = (c * other).sum(-1) / 40000
    toward = (other * axis).sum(-1) / 200
    closing = ((other - c) * axis).sum(-1) / 200
    near = np.exp(-d / 800)
    out = []
    for side in (0, 5):
        mask = live[:, None, :] & (np.arange(10) // 5 == side // 5) & (np.arange(5)[:, None] != np.arange(10))
        for x in (same, toward, closing):
            out += [(x * near * mask).sum(2), np.where(mask, x * near, 0).max(2)]
    return np.stack(out, 2)
