"""Compare withdrawal models against the prior objective model at matched observations."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    post = h[: len(dev), -1, 0, 13] > 0
    multiple = (h[: len(dev), -1, 5:, 5] > 0).sum(1) > 1
    rows = []
    for split in ("teams", "maps"):
        baseline = np.load(OUT / f"converge-{split}-local.npz")["mix_event"]
        q = np.load(OUT / f"withdraw-{split}-local.npz")
        for sample, frame in dict(post=dev[post], multiple=dev[post & multiple]).items():
            ix = frame.index.to_numpy()
            y = frame.win.to_numpy(float)
            w = weights(frame)
            old = (baseline[ix] - y) ** 2
            for k in ("mix_person", "mix_event", "mix_peer"):
                new = (q[k][ix] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        recipe=k,
                        windows=len(ix),
                        reference=w @ old,
                        brier=w @ new,
                        **interval(frame, w, old - new),
                    )
                )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out.gain, out.reference - out.brier, atol=1e-12)
    print(out.round(7).to_string(index=False))
    out.to_csv(OUT / "retreatcheck.csv", index=False)


if __name__ == "__main__":
    main()
