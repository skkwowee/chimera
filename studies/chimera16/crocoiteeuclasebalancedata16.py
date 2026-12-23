"""Align matched fits, outcomes and clock-time duel components.
Each contested connected component scores one local HP differential.
Unconnected players remain singletons. No outcome enters the graph."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclasebalancenet16 import GRID, ROOT, STATE
from crocoiteeuclasechainjoint16 import FILE as PRIOR
from crocoiteeuclasechainseed16 import FILE as SEED
from crocoitephenakitescore16 import PRICE, odds

FILE = ROOT / "crocoiteeuclasebalancedata-local.npz"
SIDE = np.where(np.arange(10) < 5, 1.0, -1.0)
SEEDS = (7731, 177, 3207)


def components(edge):
    reach = edge | edge.transpose(0, 2, 1) | np.eye(10, dtype=bool)
    for k in range(10):
        reach |= reach[:, :, k, None] & reach[:, None, k, :]
    assert np.array_equal(reach, reach.transpose(0, 2, 1))
    return reach


def main():
    with np.load(GRID) as a, np.load(STATE) as st, np.load(PRICE) as pr, np.load(PRIOR) as one, np.load(SEED) as two:
        t, u, v, s = a["t"], a["u"], a["v"], a["s"]
        ix = np.unique(t, return_index=True)[1]
        q, j = a["q"][ix], a["j"][ix]
        for bank in (st, pr):
            np.testing.assert_array_equal(s, bank["s"])
        hp = st["hp"][q, j] / 100
        live = hp > 0
        change = hp - st["hp"][q, j + 2] / 100
        np.testing.assert_allclose(change[t, u], hp[t, u] * a["y"][:, 2], atol=1e-7)
        out = dict(q=q, j=j, s=s, t=t, u=u, hp=hp, actual=change, win=pr["y"][q], live=live)
        x = a["x"]
        watch = x[:, :, [18, 24, 30, 36]] > 0

        def link(k):
            edges = np.zeros((len(q), 10, 10), bool)
            edges[t[:, None], u[:, None], v] = k & a["live"]
            return components(edges)

        out["project"] = link(watch.any(2))
        out["now"] = link(watch[:, :, 0])
        out["line"] = link((x[:, :, [17, 23, 29, 35]] > 0).any(2))
        out["close"] = link(x[:, :, 82] < np.log1p(700))
        perm = rotate(live)
        out["wrong"] = out["project"][np.arange(len(q))[:, None, None], perm[:, :, None], perm[:, None, :]]
        out["event"] = link(a["pair"][:, :, 0] > 0)
        size = out["project"].sum(2)
        out["size"] = size
        out["duels"] = ((size > 1) / size).sum(1).round().astype(int)
        print(np.bincount(out["duels"]), np.bincount(size[live]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            out[key + "combat"] = odds(pr[key + "combat"])[q] + (hp - st["hp"][q, 0] / 100) @ SIDE
            for mode in ("base", "strong", "both"):
                out[key + mode] = np.stack([one[key + mode], two[key + mode + "177"], two[key + mode + "3207"]])
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
