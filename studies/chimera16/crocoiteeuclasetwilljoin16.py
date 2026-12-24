"""Match the final scheduled pre-kill read to the death-tick reaction panel. Pair known at death only."""

import numpy as np
from crocoiteeuclasehankdistill16 import data, folds, read, weave
from crocoiteeuclasespooldata16 import store as spool
from crocoiteeuclasetwillstate16 import store


def main():
    b, *_ = data()
    s = read("state", store)
    h = read("data", weave)
    a = read("rescue", store)
    o = read("data", spool)
    f = read("field", spool)
    i, j = f["i"], f["j"]
    ix = np.flatnonzero(a["actual"])
    ii = h["i"][a["pair"][ix]]
    tick = h["tick"][ii] + h["dt"][ii]

    def key(r, t, j):
        return (r.astype(np.int64) * 10**7 + t) * 10 + j

    keys = key(h["r"][ii], tick, a["j"][ix])
    order = np.lexsort((h["dt"][ii], keys))
    cutoff = o["tick"][i] - o["lag"][i]
    find = key(o["r"][i], cutoff, j)
    choose = order[np.searchsorted(keys[order], find)]
    np.testing.assert_array_equal(keys[choose], find)
    src = ii[choose]
    ix = ix[choose]
    np.testing.assert_array_equal(s["a"][src], o["u"][i])
    np.testing.assert_array_equal(s["v"][src], o["v"][i])
    np.testing.assert_array_equal(a["y"][ix], f["reply"])
    np.testing.assert_array_equal(src < int(h["size"]), o["core"][i])
    for (k, tr, te), (key0, tr0, te0) in zip(folds(b, h["src"][src]), folds(b, o["src"][i]), strict=True):
        assert k == key0
        np.testing.assert_array_equal(te, te0)
        np.testing.assert_array_equal(tr, tr0)
    edge = a["edge"][ix]
    z = read("features", weave)
    alt = a["swap"][ix]
    print("lead", np.percentile(h["dt"][src], [0, 25, 50, 75, 100]))
    out = dict(
        ix=ix, dt=h["dt"][src], role=a["role"][ix], wrong=a["role"][alt], aim=z["now"][edge], cue=z["sound"][edge]
    )
    np.savez(store("join"), **out)


if __name__ == "__main__":
    main()
