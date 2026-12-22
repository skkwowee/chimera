"""Erythrite. Roster distribution at one, three, four and six seconds.
A reply must kill the opening killer within two seconds of the opening
and before the horizon. Ended rounds stay in the sample. As in Roselite
the first death ties break in slot order. No eligible opening is null.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from erythritenet16 import ROOT, development, g, prepare, support, targets, tensor, torch, train
from seranditeaudit16 import outcomes, replies

FILE = ROOT / "erythritespan-counts-local.npz"


def window(z, h):
    first, dead = outcomes(z, h)
    v, k, a, lead, end, _ = replies(z, first)
    r = np.arange(len(v))
    ok = (first > 0) & (k >= 0) & (k // 5 != v // 5) & z["live"][r, k]
    valid = (
        ok
        & (a >= 0)
        & (a // 5 == v // 5)
        & (a != v)
        & (end > lead)
        & (end <= h)
        & (end - lead <= 128)
        & z["live"][r, a]
    )
    return np.where(ok, 1 + 5 * v + k % 5, 0), np.where(valid, a + 1, 0), dead


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = support(inputs, z)("joint")
    a, b, *_, dead = targets(z)
    for v, w in zip(window(z, 128), (a, b, dead), strict=True):
        np.testing.assert_array_equal(v, w)
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for h in (64, 192, 256, 384):
            a, b, dead = window(z, h)
            y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, "split") for seed in (761, 762)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            t, c = np.indices((6, 6)).reshape(2, -1)
            assert (
                p[
                    (t[None, :] > z["live"][:, :5].sum(1)[:, None]) | (c[None, :] > z["live"][:, 5:].sum(1)[:, None])
                ].max()
                < 1e-6
            )
            save[split + "_" + str(h)] = p
            print(split, h, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
