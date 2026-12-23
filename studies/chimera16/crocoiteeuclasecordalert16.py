"""First net gun-kill lead bookmark. Time the start of the final uninterrupted lead."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordvalue16 import OUT, SPLITS, H, load, prob, store


def events(b, z):
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, p, w, gun, kind, _ = f["events"].T
    ok = (kind == 1) & (gun == 1) & (p >= 0) & (w >= 0) & (w // 5 != p // 5)
    s = b["s"]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    keys = np.r_[np.sort((100 * r[ok].astype(np.int64) + w[ok]) * 10**7 + t[ok]), 10**18]
    lag = keys[np.searchsorted(keys, clock + 32, "right")] - clock
    return np.where(b["alive"] & (lag <= z["remaining"][s, None]), lag, 10**10)


def main():
    b, z, _, _ = load()
    ids = z["r"][b["s"]]
    ticks = z["t"][b["s"]] + 32
    rank = np.lexsort((b["killer"], ticks, ids))
    with np.load(store("horizon")) as f:
        keep = f["keep"]
        y = f["net"]
    lag = events(b, z)
    total = len(np.unique(ids[keep]))
    rows = []
    with np.load(store("forecast")) as net:
        for h, end in enumerate(H):
            step = np.where(lag <= end, np.where(np.arange(10) < 5, -1, 1), 0)
            np.testing.assert_array_equal(step.sum(1)[keep], y[keep, h])
            # Net margin immediately before each tick, with simultaneous kills grouped.
            before = ((lag[:, None, :] < lag[:, :, None]) * step[:, None, :]).sum(2)
            last = np.where((before * np.sign(y[:, h, None]) <= 0) & (lag <= end), lag, 0).max(1)
            for split in SPLITS:
                for tag in ("state", "geometry", "both", "recent"):
                    p = prob(net[split + "_" + tag], h)[:, [0, 2]]
                    pred = p.max(1)
                    side = 2 * p.argmax(1) - 1
                    correct = side * y[:, h] > 0
                    for cut in (0.35, 0.45, 0.55, 0.65, 0.75):
                        q = rank[keep[rank] & (pred[rank] >= cut)]
                        if not len(q):
                            continue
                        q = q[np.unique(ids[q], return_index=True)[1]]
                        hit = q[correct[q]]
                        lead = (last[hit] - 32) / 64
                        first = (lag[hit].min(1) - 32) / 64
                        assert (lead >= first).all()
                        rows.append(
                            dict(
                                split=split,
                                tag=tag,
                                end=end,
                                cut=cut,
                                total=total,
                                n=len(q),
                                hits=len(hit),
                                miss=len(q) - len(hit),
                                even=(y[q, h] == 0).sum(),
                                observed=len(hit) / len(q),
                                predicted=pred[q].mean(),
                                coverage=len(q) / total,
                                first=np.median(first) if len(hit) else np.nan,
                                lead=np.median(lead) if len(hit) else np.nan,
                                timely=(first >= 0.5).sum(),
                            )
                        )
                        if split == "strict" and tag == "both" and cut == 0.45 and end in (224, 352):
                            for index in (hit, q[side[q] * y[q, h] < 0], q[y[q, h] == 0]):
                                for u in index[:2]:
                                    print(
                                        end, ids[u], ticks[u], pred[u], side[u], y[u, h], last[u], lag[u, lag[u] <= end]
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
