"""Within each exposure, rank the teammates who damage the spotter next."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from social16 import peer_index
from spothelp16 import orientation


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    s = np.load(OUT / "spots-local.npy", mmap_mode="r")[: len(dev), -1]
    row, src, dst = np.where(s)
    live = h[: len(dev), -1, :, 5] > 0
    ids = np.arange(10)
    eligible = live[row] & (ids // 5 == dst[:, None] // 5) & (ids != dst[:, None])
    shared = (eligible & s[row, :, src]).any(1)
    print(
        "Shared target slots and windows", len(set(zip(row[shared], dst[shared], strict=True))), len(set(row[shared]))
    )
    alt = peer_index(live)[row, src]
    delay = np.load(OUT / "outcomes-local.npz")["damage"][row, :, src]
    delay = np.where(eligible & (delay > 0), delay, 999)
    earliest = delay.min(1)
    results = []
    for seconds in (1, 2, 5):
        valid = (
            (earliest <= 64 * seconds)
            & (eligible.sum(1) >= 2)
            & (alt != src)
            & ((delay == earliest[:, None]).sum(1) == 1)
        )
        for subset, ok in (("all", valid), ("unshared", valid & ~shared)):
            correct = delay.argmin(1)
            for key, opp in (("spotter", src), ("rotated", alt)):
                now = orientation(h, row, opp, -1)
                past = orientation(h, row, opp, -2)
                distance = np.linalg.norm(h[row, -1, :, :3] - h[row, -1, opp, :3][:, None], axis=2)
                for feature, v in (("nearest", -distance), ("current", now), ("change", now - past)):
                    top = np.where(eligible, v, -np.inf).argmax(1)
                    assert eligible[ok, top[ok]].all()
                    results.append(
                        dict(
                            subset=subset,
                            seconds=seconds,
                            opponent=key,
                            feature=feature,
                            links=ok.sum(),
                            windows=np.unique(row[ok]).size,
                            series=len(set(dev.series.to_numpy()[row[ok]])),
                            hits=(top[ok] == correct[ok]).sum(),
                            chance=(1 / eligible[ok].sum(1)).mean(),
                        )
                    )
    t = pd.DataFrame(results)
    print(t.to_string(index=False))
    t.to_csv(OUT / "helpchoice.csv", index=False)


if __name__ == "__main__":
    main()
