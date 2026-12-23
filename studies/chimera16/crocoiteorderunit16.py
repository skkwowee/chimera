"""Count repeated exposures, tick ties and actual first damage ordering.
Keep all row identifiers local. Publish sample counts only.
"""

import numpy as np
import pandas as pd
from crocoiteordernet16 import order
from crocoiteorderscore16 import FILE, labels, local, m, plans, read


def main():
    z, _, bank = read(FILE)
    b = local(z, bank)
    bins, _, a, h = labels(z, bank)
    y = order(a, h)
    u, helper, rival = [bank[key] for key in ("player", "helper", "rival")]
    assert ((u // 5 == helper // 5) & (u != helper) & (u // 5 != rival // 5)).all()
    keys = np.c_[b["r"], b["t"], u, helper, rival]
    unique, rev, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    rev = rev.ravel()
    _, first = np.unique(rev, return_index=True)
    np.testing.assert_array_equal(y, y[first[rev]])
    r, n = np.unique(b["r"], return_counts=True)
    times, ix = np.unique(unique[:, 0], return_index=True)
    np.testing.assert_array_equal(times, r)
    ties = unique[:, 1] == unique[ix[np.searchsorted(r, unique[:, 0])], 1]
    outside = (u != b["u"]) & (helper != b["u"]) & (rival != b["u"])
    top = int(np.ceil(len(r) / 10))
    rows = [
        dict(
            scope="all",
            rows=len(y),
            misses=len(np.unique(bank["ix"])),
            rounds=len(r),
            ticks=len(np.unique(keys[:, :2], axis=0)),
            tuples=len(unique),
            repeats=(counts - 1).sum(),
            busiest_decile=np.sort(n)[-top:].sum(),
            tied_first=(np.unique(unique[ties, 0], return_counts=True)[1] > 1).sum(),
            outside_rows=outside.sum(),
            dual=(y >= 5).sum(),
            same_bin=np.isin(bins, [4, 8]).sum(),
            rival_first=np.isin(y, [5, 6]).sum(),
            helper_first=np.isin(y, [7, 8]).sum(),
            tie=(y == 9).sum(),
        )
    ]
    for scope, (ids, reduce) in plans(b, bank).items():
        p = reduce(np.eye(10)[y])
        np.testing.assert_allclose(p.sum(1), 1)
        rows.append(
            dict(
                scope=scope,
                rows=len(p),
                rounds=len(np.unique(ids)),
                **{"class_" + str(j): v for j, v in enumerate(p.mean(0))},
            )
        )
    print(rows[0])
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteorderunit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
