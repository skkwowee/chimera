"""Viburnum exploratory decomposition. Which deaths interact?

Split both joint distributions into the injured pair and everyone
else. Restore dependence inside each block while making the two
blocks independent. Keep all individual risks exactly constant.
Averages use every development clock, including resolved rounds.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from rotateroute16 import bootstrap
from viburnumnet16 import BITS
from viburnumscore16 import BANK, FILE, SETS, START, align, laws, product, read, truth


def main():
    d = development()[0]
    with np.load(FILE) as f:
        t = dict(f)
    x = np.arange(len(t["r"]))
    rows = []
    for clock in (16, 0):
        with np.load(BANK if clock else START) as f:
            u = dict(f)
        y = truth(t if clock else align(t), u)["index"]
        alive = t["alive"][:, :, clock // 8]
        size = alive.reshape(len(x), 2, 5).sum(-1)
        duo = alive[x, t["hero"]] & alive[x, t["threat"]]
        stats = bootstrap(d, t["r"])
        # Reindex each clock to make the focal pair the low two bits.
        order = np.argsort(np.where(t["roles"][:, :, 0], -2, np.where(t["roles"][:, :, 1], -1, np.arange(10))))
        perm = np.rint(BITS[order].astype(float) @ SETS.T).astype(int)
        target = (y[:, None] == perm).argmax(-1)
        for s in ("strict", "clean"):
            q = laws(read(t, s, "joint", clock == 0))
            j = q["mass"][x[:, None], perm].reshape(len(x), 256, 4)
            p = product(q["death"][x[:, None], order]).reshape(j.shape)

            def score(a, target=target):
                b = a.reshape(len(x), 1024)
                return 1 + np.einsum("ij,ij->i", b, b) - 2 * b[x, target]

            direct = score(j)
            for name, one, two in [("none", p, p), ("pair", p, j), ("others", j, p), ("blocks", j, j)]:
                a = one.sum(-1, keepdims=True) * two.sum(1, keepdims=True)
                np.testing.assert_allclose(
                    a.reshape(len(x), 1024) @ SETS.astype(float), q["death"][x[:, None], order], atol=1.0e-6
                )
                ref = score(a)
                for scope, mask in dict(
                    all=x >= 0, both=duo, broken=~duo, full=size.sum(-1) == 10, last=size.max(1) == 1
                ).items():
                    if not mask.any():
                        continue
                    test = stats if scope == "all" else bootstrap(d, t["r"][mask])
                    rows.append(
                        dict(
                            split=s,
                            clock=clock,
                            scope=scope,
                            ref=name,
                            n=mask.sum(),
                            score=direct[mask].mean(),
                            base=ref[mask].mean(),
                            **test((ref - direct)[mask]),
                        )
                    )
                    if scope == "all":
                        print(s, clock, name, rows[-1]["base"])
    pd.DataFrame(rows).to_csv(OUT / "viburnumpartition.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
