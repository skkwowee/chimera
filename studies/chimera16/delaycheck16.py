"""Check isolation of the prior-tick refit and changes to first spectator calls."""

import numpy as np
import pandas as pd
from delayrisk16 import data, signature
from history16 import OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, y, x = data(d, h, True)
    a, b, c, original = data(d, h)
    for u, v in zip((a, b, c), (r, j, y), strict=True):
        np.testing.assert_array_equal(u, v)
    changed = np.any(x["long"] != original["long"], 1)
    assert changed.sum() == 20 and (r[changed] >= n).all()
    assert set(d["map"].iloc[r[changed]]) == {"dust2"}
    np.testing.assert_array_equal(np.where((x["long"] != original["long"]).any(0))[0], [23, 24])
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"delayrisk-{split}-local.npz")
        new = np.load(OUT / f"delayriskprior-{split}-local.npz")
        assert new["signature"].item() == signature(x)
        q, k = new["r"], new["j"]
        np.testing.assert_array_equal([q, k], [old["r"], old["j"]])
        f = d.iloc[q]
        group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()

        def first(cache, q=q, k=k, f=f, group=group):
            p = cache["long"][:, 2]
            order = np.lexsort((k, -p, f.seconds.to_numpy(), group))
            high = order[p[order] >= 0.2]
            return high[np.unique(group[high], return_index=True)[1]]

        before, after = first(old), first(new)
        for scope, mask in dict(all=q >= 0, dust2=f["map"].to_numpy() == "dust2").items():
            delta = np.column_stack([new[key][mask] - old[key][mask] for key in ("move", "short", "long", "reverse")])
            if split == "maps" and scope == "dust2":
                np.testing.assert_allclose(delta, 0, atol=1e-12)
            ix = before[mask[before]]
            iy = after[mask[after]]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    n=len(delta),
                    max_abs=np.abs(delta).max(),
                    before=len(ix),
                    after=len(iy),
                    unchanged=len(np.intersect1d(ix, iy)),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "delaycheck.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
