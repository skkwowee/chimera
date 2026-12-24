"""Two seconds from the opening kill. Require an actual live alternative shooter."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurfield16 import G, V, relay, store
from scipy.special import expit


def options(f, count):
    m = np.c_[count, f["base"], f["distance"], f["move"]]
    v = np.c_[m, f["view"]]
    d = np.c_[v, f["backup"][:, :3]]
    return dict(
        team=np.c_[count, f["base"][:, 0]],
        motion=m,
        pair=v,
        range=d,
        sight=np.c_[d, f["backup"][:, 3:6]],
        support=np.c_[v, f["backup"]],
        wrong=np.c_[v, f["wrong"]],
        stale=np.c_[v, f["past"]],
        both=np.c_[v, f["backup"], f["attack"]],
        action=np.c_[v, f["backup"], f["act"]],
    )


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(relay("grid")) as n,
        np.load(relay("roster")) as roster,
        np.load(store("data")) as a,
        np.load(store("field")) as f,
    ):
        src = q[n["i"]]
        i, j = f["i"], f["j"]
        g, v = G[j], V[j]
        count = roster["live"].reshape(-1, 2, 5).sum(2)
        own = count[i, v // 5]
        opp = count[i, g // 5]
        possible = own > 1
        true = (g == a["g"][i]) & (v == a["v"][i])
        assert true.sum() == (a["kill"] > 0).sum()
        assert not (true & ~possible & (a["trade"][i] > 0)).any()
        train = np.flatnonzero(true & possible)
        y = a["trade"][i[train]] > 0
        print(len(train), y.sum())
        out = dict(possible=possible, true=true)
        for name, x in options(dict(f), np.c_[own, opp]).items():
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, src[i[train]]]
                te = b[k + "te"][:, src].argmax(0)
                w = fit(x[train], y, tr, 120)[te]
                p = expit(w[i, 0] + np.einsum("ij,ij->i", x, w[i, 1:]))
                out[k + name] = p * possible
            print(name)
    np.savez(store("reply"), **out)


if __name__ == "__main__":
    main()
