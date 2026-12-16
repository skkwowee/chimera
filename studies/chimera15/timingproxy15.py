"""Compare different temporal summaries on identical partial-outcome windows."""

import numpy as np
import pandas as pd
from proxy15 import main
from rotations15 import FRESH
from swing15 import DEST

MODES = ("sign", "first", "area", "recent", "late", "early2", "agreement")


def trajectories(h, idx, eligible, full, delta):
    i = np.flatnonzero(eligible)
    assert (idx[i] >= 0).all()
    hp = h[idx[i], 6:17, :, 5].astype(float)
    np.testing.assert_array_equal(hp[:, 0], h[i, -1, :, 5])
    assert (np.diff(hp, axis=1) <= 0).all()
    lost = (hp[:, :1] - hp[:, 1:]).reshape(-1, 10, 2, 5).sum(3)
    path = lost[:, :, 1] - lost[:, :, 0]
    np.testing.assert_array_equal(path[:, -1], delta[i])
    first = path[np.arange(len(i)), (path != 0).argmax(1)]
    last = path[:, -1]
    changes = np.diff(path, axis=1, prepend=0)
    recent = changes[np.arange(len(i)), 9 - (changes[:, ::-1] != 0).argmax(1)]
    targets = dict(
        sign=last,
        first=first,
        area=path.sum(1),
        recent=recent,
        late=last - path[:, 3],
        early2=path[:, 3],
        agreement=np.sign(path).mean(1),
    )
    data = {}
    rows = []
    for name, value in targets.items():
        v = value if name == "agreement" else np.sign(value)
        data[name] = np.full(len(h), 0.5)
        data[name][i] = 0.5 + 0.5 * v
        for group, mask in [("all", np.ones(len(i), bool)), ("ten", full[i])]:
            a = v[mask] * np.sign(last[mask])
            rows.append(
                dict(
                    rule=name,
                    group=group,
                    total=len(a),
                    same=(a > 0).sum(),
                    neutral=(a == 0).sum(),
                    opposite=(a < 0).sum(),
                    mean_strength=np.abs(a).mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(DEST / "timingproxy_labels.csv", index=False)
    return data


if __name__ == "__main__":
    main("timingproxy", FRESH, MODES, trajectories=trajectories)
    np.testing.assert_allclose(
        np.load(DEST / "timingproxy-sign.npy"), np.load(DEST / "proxyroles-sign.npy"), rtol=0, atol=1e-6
    )
