"""Assess individual exit probabilities and expected net count without assuming independence."""

import numpy as np
import pandas as pd
from exitcurve15 import labels
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main(study="exitcurve", modes=("moving", "side", "direct")):
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    q = windows(dev, h)[1]["quiet"]
    first = dev[q].sort_values("seconds").drop_duplicates(["series", "demo", "round"])
    truth = labels(h)[0][: len(dev)].cumsum(2)[:, :, :3]
    assert len(first) == 571
    rows = []
    for suffix in ("", "maps"):
        prefix = study + suffix
        pred = {k: np.load(DEST / f"{prefix}-local-{k}.npy").astype(float) for k in modes}
        p = pred["moving"].reshape(-1, 2, 5, 3)
        pred["pooled"] = p.mean(2, keepdims=True).repeat(5, axis=2).reshape(truth.shape)
        pred["peer"] = np.roll(p, 1, axis=2).reshape(truth.shape)
        for sample, frame in dict(first=first, window=dev[q]).items():
            ix = dev.index.get_indexer(frame.index)
            assert (ix >= 0).all() and (h[ix, -1, :, 5] > 0).all()
            w = weights(frame) if sample == "first" else np.full(len(ix), 1 / len(ix))
            for j, horizon in enumerate((10, 20, 30)):

                def loss(z, ix=ix, j=j):
                    error = z[ix, :, j] - truth[ix, :, j]
                    a = error[:, :5].sum(1)
                    b = error[:, 5:].sum(1)
                    return dict(player=(error**2).mean(1), net=(a - b) ** 2, total=(a + b) ** 2)

                new = loss(pred["moving"])
                for name, z in pred.items():
                    if name == "moving":
                        continue
                    for task, old in loss(z).items():
                        if name in ("pooled", "peer") and task != "player":
                            np.testing.assert_allclose(old, new[task], atol=1e-8)
                            continue
                        rows.append(
                            dict(
                                split=suffix or "teams",
                                sample=sample,
                                windows=len(ix),
                                horizon=horizon,
                                task=task,
                                control=name,
                                recipe="moving",
                                reference=w @ old,
                                brier=w @ new[task],
                                **interval(frame, w, old - new[task]),
                            )
                        )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / f"{study}.csv", index=False)
    print(table[(table["sample"] == "first") & (table.split == "maps")].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
