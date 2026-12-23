"""Separate refreshed distance from heading in unordered encounter selection."""

import numpy as np
import pandas as pd
from crocoiteeuclasehingematch16 import SPLITS, T, blocks, data, gpu, labels, load, solve, store
from crocoiteeuclasehingescore16 import OUT, glint, pack, score, units, unpack


def main():
    b, z, d, _ = load()
    f = data()
    ids, u = np.unique(z["r"][b["s"]], return_inverse=True)
    groups = units(dict(r=ids), u, dict(all=f["keep"]))
    r, j, _ = labels(f)
    mask = f["mask"][:, T]
    y = gpu(np.eye(25)[j])
    designs = dict(blocks(b, z, f))
    # The first added pooled column is twice the decayed near score.
    x = designs["aim"][:, :, : designs["base"].shape[2] + 1]
    a = gpu(x[r])
    valid = gpu(mask[r]).bool()
    rows = []
    with np.load(store("match")) as bank, np.load(glint("align")) as ref:
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            w = np.vstack([solve(a, valid, y, t) for t in np.array_split(tr, (len(tr) + 4) // 5)])
            logits = np.einsum("ijk,ik->ij", x, w[b[split + "_te"].argmax(0)])
            q = np.exp(logits) * mask
            m, p = unpack(ref[split + "_half_first"])
            vals = {}
            for name in ("range", "base", "aim", "turn", "old", "wrong"):
                prob = q / q.sum(1, keepdims=True).clip(1e-20) if name == "range" else bank[split + "_" + name]
                diff = pack(prob * m.sum(1, keepdims=True), p) - f["y"]
                vals[name] = ((diff**2).sum(1) + diff.sum(1) ** 2)[:, None]
            for base in ("range", "aim"):
                score(rows, d, groups, split, "range", vals, ["first"], base)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehingerange.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
