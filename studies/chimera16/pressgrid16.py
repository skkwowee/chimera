"""Pair surviving carriers with static-site history. All development, pre- and postplant.

Use radargrid16's site, player and distance conventions. Keep the poses
at -2s, -1s and cutoff and audit inventory alignment separately by map.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "radargrid-local.npz") as z:
        live = z["live"]
        ages = z["lags"][::2]
        dist = z["dist"][:, :, ::2]
        nav = z["nav"][:, :, ::2]
    np.testing.assert_array_equal(ages, [128, 64, 0])
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    np.testing.assert_array_equal((dist > 0).all((1, 2, 4)), live)
    carrier = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 0] > 0
    assert not (carrier & ~live).any() and not carrier[:, 5:].any()
    assert carrier.sum(1).max() == 1
    pre = h[:, -1, :, 13].max(1) == 0
    line = dist[:, :, -1, :, 1]
    route = dist[:, :, -1, :, 0]
    rows = []
    for label, mask in (("core", np.arange(len(d)) < n), ("extra", np.arange(len(d)) >= n)):
        for m, idx in d.groupby("map").indices.items():
            ix = idx[mask[idx]]
            if not len(ix):
                continue
            a = ix[pre[ix]]
            c = carrier[a]
            valid = nav[a, :, -1].all(1)
            flip = route[a].argmin(1) != line[a].argmin(1)
            rows.append(
                dict(
                    split=label,
                    map=m,
                    n=len(ix),
                    pre=len(a),
                    live=live[a].sum(),
                    both_nav=valid.sum(),
                    carrier=c.sum(),
                    carrier_nav=(valid & c).sum(),
                    carrier_site_disagree=(flip & c).sum(),
                    post_carrier=carrier[ix[~pre[ix]]].sum(),
                )
            )
    table = pd.DataFrame(rows)
    assert table.n.sum() == len(d)
    table.to_csv(OUT / "pressgrid.csv", index=False)
    print(table.groupby("split").sum(numeric_only=True).to_string())
    np.savez_compressed(OUT / "pressgrid-local.npz", dist=dist, nav=nav, live=live, carrier=carrier, ages=ages)


if __name__ == "__main__":
    main()
