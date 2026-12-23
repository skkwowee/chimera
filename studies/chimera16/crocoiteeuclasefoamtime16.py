"""Conditional first gun kill time given each hypothetical shooter and target."""

import numpy as np
from crocoiteeuclaseemberhazard16 import OUT
from crocoiteeuclaseemberrace16 import SPLITS, features, gpu, load, solve
from crocoiteeuclaseemberrace16 import store as ember


def store(k):
    return OUT / ("crocoiteeuclasefoam" + k + "-local.npz")


def expand(x):
    # Relative to the last interval. Shared linear time trend plus early pulse.
    n = len(x)
    t = np.arange(5)[None, :, None]
    return np.concatenate(
        [np.broadcast_to(np.eye(5) * 3, (n, 5, 5)), x[:, None, :] * (5 - t) * 0.2, x[:, None, :] * (t == 0) * 0.5], 2
    )


def main():
    b, _, _, _ = load()
    with np.load(ember("pair")) as f:
        f = dict(f)
    r, j = np.where(f["y"] & f["keep"][:, None])
    bins = (f["times"][r, 0] - 1) // 32
    out = {}
    for name in ("flat", "action", "response"):
        x = features(f, "response" if name == "flat" else name)[:, :, 1:]
        if name == "flat":
            x = x[:, :, :0]
        train = expand(x[r, j])
        y = gpu(bins[:, None] == np.arange(5))
        mask = gpu(np.ones((len(r), 5)))
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            w = np.vstack(
                [
                    solve(gpu(train), mask, y, part, penalty=20).cpu().numpy()[:, :, 0]
                    for part in np.array_split(tr, (len(tr) + 7) // 8)
                ]
            )
            q, p = np.where(f["mask"])
            result = np.zeros((*f["mask"].shape, 6))
            fold = b[split + "_te"].argmax(0)
            for start in range(0, len(q), 8192):
                s = slice(start, start + 8192)
                score = np.einsum("ijk,ik->ij", expand(x[q[s], p[s]]), w[fold[q[s]]])
                a = np.exp(np.c_[score, np.zeros(len(score))])
                result[q[s], p[s]] = a / a.sum(1, keepdims=True)
            np.testing.assert_allclose(result[q, p].sum(1), 1)
            out[split + "_" + name] = result
        print(name)
    np.savez(store("time"), **out)


if __name__ == "__main__":
    main()
