"""Fit separate first-two count prices inside each development training fold."""

import numpy as np
from crocoiteeuclasesphenescore16 import GRID, OUT, SPLITS, graph, load, m, price, terms

FILE = OUT / "crocoiteeuclaseagatetable-local.npz"


def main():
    b, z, d, _ = load()
    f, g, _, tie, *_ = graph(b)
    lost = (f.astype(int) + g).reshape(-1, 2, 25).sum(2)
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    t = b["state"][:, 0]
    label = terms(size, lost, t, "count")
    query = terms(size[:, None], np.minimum(GRID[None], size[:, None]), t[:, None], "count")
    out = {}
    for split in SPLITS:
        q = []
        for tr in b[split + "_tr"]:
            keep = tr & ~tie
            xx, st = m.transform(b["state"], keep)
            w = m.logistic(np.c_[xx, 4 * label[keep]], b["win"][keep], penalty=120)
            base = st(b["state"]) @ w[: xx.shape[1]]
            q.append(m.expit(base[:, None] + query @ (4 * w[xx.shape[1] :])))
        q = np.stack(q)
        np.testing.assert_allclose(
            q[b[split + "_te"].argmax(0), np.arange(len(t))], price(b, lost, tie, split)[0], atol=1e-7
        )
        out[split] = q.astype("f")
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
