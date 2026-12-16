"""Score phase-specific winner forecasts and contributions to overall Brier."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from phasegru15 import MODES, SEEDS, auxiliary
from swing15 import DEST, load_forecasts, weights


def check():
    t = np.arange(5) * 2
    obs = np.zeros((5, 4))
    obs[:, 0] = t
    h = np.ones((5, 17, 10, 14))
    dist = np.ones((5, 5, 10, 2), np.float32)
    valid = t[:, None] >= t[::-1]
    for mode in MODES:
        result = auxiliary(dist, obs, h, mode)
        assert (result[~valid] == 0).all()
        if mode not in ("clock", "ordinary"):
            assert (result[valid][:, :, 1] == 1).all()


def main():
    from features14 import development

    d, h, _, _ = development()
    dev, _, m = load_forecasts()
    mask = h[: len(dev), -1, 0, 13] > 0
    sub = dev[mask]
    y = sub.win.to_numpy()
    ref = m["candidate"]["win"][:, 1]
    original = weights(dev) @ ((ref - dev.win.to_numpy()) ** 2)
    base = ref[mask]
    w = weights(dev)[mask]
    sw = weights(sub)
    p = {}
    for mode in MODES:
        raw = np.load(DEST / f"phasegru-{mode}.npy")
        assert raw.shape == (len(SEEDS), 3, len(sub)) and 0 <= raw.min() <= raw.max() <= 1
        p[mode] = raw.mean(1)
    rows = []
    for share in (1, 0.25):
        scores = {"pool18": np.broadcast_to((base - y) ** 2, (3, len(y)))}
        for name, a in p.items():
            scores[name] = np.stack([((1 - share) * base + share * v.mean(0) - y) ** 2 for v in (a, a[:3], a[3:])])
        for ctrl, key in [("pool18", k) for k in MODES] + [(k, "route") for k in MODES if k != "route"]:
            diff = scores[ctrl] - scores[key]
            rows.append(
                dict(
                    share=share,
                    control=ctrl,
                    recipe=key,
                    phase=sw @ scores[key][0],
                    overall=original - w @ (scores["pool18"][0] - scores[key][0]),
                    first=w @ diff[1],
                    second=w @ diff[2],
                    **interval(sub, w, diff[0]),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "phasegru.csv", index=False)
    print(table[table.share == 0.25].round(6).to_string(index=False))


if __name__ == "__main__":
    check()
    main()
