"""Coverage and source-direction diagnostics for live opponent spotting lists."""

import sys

import numpy as np
import pandas as pd
from cuecheck16 import look
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    partial = "--partial" in sys.argv
    if partial:
        names = d.series.astype(str) + "/" + d.demo
        s = np.zeros((*h.shape[:3], 10), bool)
        for name, ix in d.groupby(names).indices.items():
            file = OUT / "spots_cache" / (name.replace("/", "_") + ".npy")
            if not file.exists():
                continue
            s[ix] = np.load(file)
    else:
        from cuecheck16 import devlinks

        s = np.load(OUT / "spots-local.npy", mmap_mode="r")
        np.testing.assert_array_equal(s[:n], devlinks(dev))
    assert s.shape == (*h.shape[:3], 10)
    flagged = np.load(DEST / "observed_local.npy", mmap_mode="r")[..., 0] > 0
    assert not s.any(3)[h[..., 5] <= 0].any() and not s.any(2)[h[..., 5] <= 0].any()
    rows = []
    for group, selection in [("development", slice(0, n)), ("extra", slice(n, None))]:
        links = s[selection]
        i, t, a, b = np.where(links[:, 1:] & ~links[:, :-1])
        if not len(i):
            continue
        t += 1
        x = h[selection][i, t, a]
        y = h[selection][i, t, b]
        delta = y[:, :3] - x[:, :3]
        unit = delta / np.linalg.norm(delta, axis=1).clip(min=1)[:, None]
        direct = (look(x) * unit).sum(1)
        back = -(look(y) * unit).sum(1)
        solo = ~links[i, t, b, a]
        rows.append(
            dict(
                group=group,
                current=int(links[:, -1].sum()),
                windows=int(links[:, -1].any((1, 2)).sum()),
                onsets=len(i),
                unilateral=int(solo.sum()),
                flagged=flagged[selection][i, t, b].mean(),
                source_cos=direct[solo].mean(),
                target_cos=back[solo].mean(),
            )
        )
    out = pd.DataFrame(rows)
    print(out.round(5).to_string(index=False))
    if not partial:
        assert len(out) == 2 and (out.source_cos > out.target_cos).all()
        out.to_csv(OUT / "spots.csv", index=False)


if __name__ == "__main__":
    main()
