"""Pair each eligible event with the first regularly scheduled read at or after the kill."""

import numpy as np
from crocoiteeuclasewarpsample16 import data, keel, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    at = read("access", keel)
    q = read("next", keel)
    r = n["r"]
    i = at["i"]
    np.testing.assert_array_equal(at["r"], r[i])
    assert len(i) == len(np.unique(i))
    key = r.astype(np.int64) * 10**7 + n["tick"]
    dest = at["r"].astype(np.int64) * 10**7 + at["tick"]
    order = np.argsort(key)
    pos = np.searchsorted(key[order], dest)
    j = order[pos.clip(max=len(order) - 1)]
    lag = key[j] - dest
    scheduled = (lag >= 0) & (lag < 64)
    same = (at["live"] == f["live"][j]).all(1)
    ok = scheduled & same & (q["delay"] > lag)
    assert len(np.unique(j[ok])) == ok.sum()
    before = at["tick"] - n["tick"][i]
    nearest = order[pos - 1]
    assert (r[nearest] == at["r"]).all()
    assert ((at["tick"] - n["tick"][nearest]) > 0).all()
    assert ((at["tick"] - n["tick"][nearest]) <= 128).all()
    print(
        "scheduled", scheduled.sum(), "same", ok.sum(), "zero", sum(ok & (lag == 0)), "rounds", len(np.unique(r[i[ok]]))
    )
    print("before", np.median(before), "after", np.median(lag[ok]))
    np.savez(store("match"), ok=ok, scheduled=scheduled, j=j, lag=lag, nearest=nearest, before=before)


if __name__ == "__main__":
    main()
