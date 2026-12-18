"""Do remote defenders turn toward the carrier's site after a teammate's first look?"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from social16 import peer_index


def main():
    d, h, _, _ = development()
    path = np.load(OUT / "forkpath-local.npz")
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -5:, :5, 0]
    r = np.flatnonzero((path["source"] > 0) & (inv == inv[:, -1:]).all((1, 2)))
    carrier = inv[r, -1].argmax(1)
    assert (inv[r, -1].sum(1) == 1).all()
    z = path["dist"][r, :, :, :, 0]
    live = h[r, -3, :, 5] > 0
    peer = peer_index(live)
    a = np.arange(len(r))
    site = z[a, :, 1, carrier].argmin(1)
    diff = z[a, 1 - site] - z[a, site]
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, -5:, 5:, :5]
    first = seen[:, 2].any(1) & ~seen[:, :2].any((1, 2))
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r]
    step = np.load(OUT / "demosound-local.npz")["events"][r, -4:, :, :, 0][:, :, :, 1]
    other = diff[:, 1, :5] < -300
    noise = ((fire[:, :2, :5].any(1) | step[:, :2, :5].any(1)) & other).any(1)
    # Relative route gain averaged across remote teammates, fixed site at signal time.
    pre, post = (np.diff(diff[:, :, 5:], axis=1) / 2).clip(-250, 250).transpose(1, 0, 2)
    remote = (h[r, -1, 5:, 5] > 0) & ~seen[:, :3].any((1, 3)) & ~fire[:, :2, 5:].any(1) & (z[a, site, 1, 5:] > 800)
    count = remote.sum(1)
    before = (pre * remote).sum(1) / count.clip(min=1)
    after = (post * remote).sum(1) / count.clip(min=1)
    eligible = (count > 0) & (diff[a, 1, carrier] > 300)
    rows = []
    for cue, mask in dict(
        carrier=first[a, carrier],
        peer=first[a, peer[a, carrier]] & (peer[a, carrier] != carrier),
        other=first.any(1) & ~first[a, carrier],
        none=~first.any(1),
    ).items():
        for kind, flag in dict(all=eligible, opposite=eligible & noise, quiet_opposite=eligible & ~noise).items():
            ix = mask & flag
            if not ix.any():
                continue
            sub = d.iloc[r[ix]]
            delta = after[ix] - before[ix]
            avg = pd.Series(delta).groupby(sub.series.to_numpy()).mean()
            rows.append(
                dict(
                    cue=cue,
                    group=kind,
                    windows=ix.sum(),
                    rounds=len(sub.drop_duplicates(["series", "demo", "round"])),
                    series=len(avg),
                    positive=(avg > 0).sum(),
                    pre=before[ix].mean(),
                    post=after[ix].mean(),
                    change=delta.mean(),
                    median=np.median(delta),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "bombsignal.csv", index=False)


if __name__ == "__main__":
    main()
