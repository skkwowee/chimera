"""Integrate over all first identities and continuous first times analytically."""

import numpy as np
from crocoiteeuclasesphenenet16 import ANGLE, MODES, OUT, SPLITS, graph, inputs, links, modifiers
from crocoiteeuclasesphenenet16 import FILE as NET
from scipy.special import exprel

FILE = OUT / "crocoiteeuclasesphenelaw-local.npz"


def solve(rate, w, m, normal, carry=False):
    i, j, h, ret, rep = links()
    n, l = np.nonzero(rate.sum(2))
    a = rate.astype(float)
    total = a.sum(1)
    # Competing hazards after removing casualty, excluding shooter-involved links.
    side = np.arange(50) // 25
    raw = a.transpose(0, 2, 1)
    left = (raw @ (normal * (side == 0)).T)[n, :, l]
    right = (raw @ (normal * (side == 1)).T)[n, :, l]
    x = m[n, l]
    r = np.zeros_like(left)
    s = np.zeros_like(left)
    for col, dest, idx in [(0, r, ret), (6, s, rep)]:
        effect = np.einsum("nki,nij->nkj", x, w[n, col : col + 6])
        edges = a[n[:, None], idx[l]]
        dest[:] = (np.exp(effect.clip(-3, 3)) * edges * (h[l] != i[l, None])[:, :, None]).sum(1)
    ct = j[l, None] >= 5
    left += np.where(ct, s, r)
    right += np.where(ct, r, s)
    b = left + right
    assert b.min() >= 0
    first = a[n, l] * np.exp(total[n] - total[n].cumsum(1))
    p = first * exprel(-total[n])
    live = np.exp(b - b.cumsum(1))
    full = live * exprel(-b)
    out = np.zeros((len(a), 50, 7))
    out[n, l, 0] = p.sum(1)
    for horizon in (2, 4):
        factor = np.zeros_like(b)
        for k in range(horizon):
            if carry:
                u = total[n, k]
                v = b[:, k]
                survive = first[:, k] * np.exp(-np.minimum(u, v)) * exprel(-np.abs(u - v))
                factor[:, k] += np.where(v > 1e-10, (p[:, k] - survive) / v.clip(1e-80), 0.0)
                for later in range(k + 1, horizon):
                    factor[:, later] += survive * exprel(-b[:, later])
                    survive *= np.exp(-b[:, later])
                continue
            d = horizon - 1 - k
            factor[:, :d] += p[:, k, None] * full[:, :d]
            # Last partial interval length equals one minus the first-event offset.
            u = total[n, k]
            v = b[:, d]
            end = np.exp(-np.minimum(u, v)) * exprel(-np.abs(u - v))
            q = first[:, k] * live[:, d] * (exprel(-u) - end) / v.clip(1e-80)
            factor[:, d] += np.where(v > 1e-10, q, 0.0)
        for ix, x2 in enumerate((r, s) if horizon == 2 else (r, s, left, right)):
            out[n, l, (5 if horizon == 2 else 1) + ix] = (factor * x2).sum(1)
    np.testing.assert_allclose(out[:, :, 0].sum(1), -np.expm1(-total.sum(1)), atol=1e-8)
    assert out.min() >= -1e-9
    assert (out[:, :, 3:5].sum(2) <= out[:, :, 0] + 1e-8).all()
    assert (out[:, :, 5:] <= out[:, :, 1:3] + 1e-8).all()
    return out.astype("f")


def run(file, modes, dest, pulse=None):
    b = inputs()
    normal = graph(b)[4].astype(float)
    with np.load(ANGLE) as f:
        a = dict(f)
    if pulse is not None:
        with np.load(pulse) as f:
            a.update(dict(f))
    out = {}
    with np.load(file) as f:
        for mode in modes:
            m = modifiers(a, mode)
            for split in SPLITS:
                key = split + "_" + mode
                w = f[key + "_w"][b[split + "_te"].argmax(0)]
                out[key] = solve(f[key], w, m, normal, mode.startswith("carry"))
                print(key, flush=True)
    np.savez(dest, **out)


if __name__ == "__main__":
    run(NET, MODES, FILE)
