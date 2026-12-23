"""Last sampled sightline from a prior shot or kill, never a future
trigger. Approximate field-of-view proxy only. Actor and ally histories
are separate. The within-team donor changes position but retains age."""

import numpy as np
import pandas as pd
from crocoitebearingcache16 import OUT, ROOT, labels, sample
from crocoitecostnet16 import rotate
from crocoiteonairpair16 import degrees
from crocoiteonairpair16 import sample as shots

FILE = ROOT / "crocoiteglancehistory-samples-local.npz"


def observations(z):
    items = []
    for h in (0, 8, 16, 24, 32):
        j = np.searchsorted(z["hs"], h)
        assert z["hs"][j] == h
        x = z["x"][:, np.searchsorted(z["off"], h)]
        live = x[:, :, 5] > 0
        valid = (z["t"] + h < z["plant"]) & (h <= z["remaining"])
        sight = z["view"][:, j] & (degrees(x) <= 45) & (x[:, :, 14, None] <= 0)
        q, w, p = np.where(sight & valid[:, None, None] & live[:, :, None] & live[:, None, :])
        donor = rotate(live)[q, p]
        items.append(np.c_[z["r"][q], z["t"][q] + h, w, p, x[q, p, :3], x[q, donor, :3], donor != p])
    return np.vstack(items)


def main():
    z = sample()
    s = labels(z, 256)["s"]
    raw = np.vstack([observations(z), observations(shots())])
    r, t, w, p = raw[:, :4].astype(np.int64).T
    key = ((r * 10 + w) * 10 + p) * 10**7 + t
    uniq, ix = np.unique(key, return_index=True)
    raw = raw[ix]
    x = z["x"][s, 4]
    live = x[:, :, 5] > 0
    screen = live
    slot = np.arange(10)
    q, w, p = np.where(screen[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5))
    base = z["r"][s[q]].astype(np.int64)
    tick = z["t"][s[q]]
    ally = w[:, None] // 5 * 5 + np.arange(5)
    clock = ((base[:, None] * 10 + ally) * 10 + p[:, None]) * 10**7 + tick[:, None]
    end = np.searchsorted(uniq, clock, "left")
    start = np.searchsorted(uniq, clock - 512, "left")
    age = clock - uniq[(end - 1).clip(0)]
    avail = (end > start) & live[q[:, None], ally]
    assert (age[avail] > 0).all()
    bank = dict(q=q, w=w, p=p, s=s)
    rows = []
    for name, mask in (("own", ally == w[:, None]), ("team", ally != w[:, None])):
        ok = avail & mask
        pick = np.where(ok, age, 999).argmin(1)
        i = np.arange(len(q))
        j = (end[i, pick] - 1).clip(0)
        seen = ok.any(1)
        lag = np.where(seen, age[i, pick], 999)
        count = ((end - start) * ok).sum(1)
        loc = np.where(seen[:, None], raw[j, 4:7], 0)
        wrong = np.where(seen[:, None], raw[j, 7:10], 0)
        donor = seen & (raw[j, 10] > 0)
        bank.update(
            {
                name + "_" + k: v
                for k, v in dict(seen=seen, lag=lag, count=count, loc=loc, wrong=wrong, donor=donor).items()
            }
        )
        rows.append(
            dict(
                source=name,
                n=len(q),
                seen=seen.sum(),
                rounds=len(np.unique(base[seen])),
                changed=donor.sum(),
                median=np.median(lag[seen]),
                recent=(lag <= 64).sum(),
            )
        )
    # Eligibility depends only on own history and living roster at the feed.
    seen = bank["own_seen"]
    subset = {k: v[seen] for k, v in bank.items() if k != "s"}
    np.savez(FILE, s=s, **subset)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteglancehistory.csv", index=False)


if __name__ == "__main__":
    main()
