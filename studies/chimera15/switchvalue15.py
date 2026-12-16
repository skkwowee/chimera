"""Score winner updates where the forecast suggests a change in teammate separation."""

import numpy as np
import pandas as pd
from firstweight15 import interval
from revision15 import windows
from swing15 import DEST, load_forecasts
from widest15 import distribution, targets


def main():
    from features14 import development

    d, h, r, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    prev, groups = windows(dev, h)
    q = groups["quiet"]
    y = dev.win.to_numpy()
    now = distribution(r[:n, -1, :, 0], np.ones(n, bool))[:, :, :5]
    t = targets(d, h, r)[:n, 0, 1]
    observed = ((now * t[:, :, :5]).sum(2) == 0) & (t[:, :, 5] < 0.5)
    rows = []
    for split, suffix in [("teams", ""), ("maps", "maps")]:
        models = {key: np.load(DEST / f"widejoint{suffix}-{key}.npy").mean(0) for key in ("none", "current", "moving")}
        p = np.load(DEST / f"widest-{split}-10-local.npz")
        for key in ("static", "moving"):
            z = p[key][:, :, :5]
            # At least one side where every modal player differs from the current widest set.
            switch = ~((z == z.max(2, keepdims=True)) & (now > 0)).any(2)
            for group, mask in [("expected", q & switch.any(1)), ("retained", q & ~switch.any(1))]:
                frame = dev[mask]
                assert len(frame) > 0 and frame.series.nunique() == 16
                w = np.full(len(frame), 1 / len(frame))
                for model, v in models.items():
                    old = v[prev[mask]]
                    new = v[mask]
                    before = (old - y[mask]) ** 2
                    after = (new - y[mask]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            selector=key,
                            group=group,
                            model=model,
                            windows=len(frame),
                            intact=(t[mask, 0, 5] < 0.5).mean(),
                            changed=observed[mask].any(1).mean(),
                            revision=w @ abs(new - old),
                            reference=w @ before,
                            brier=w @ after,
                            **interval(frame, w, before - after),
                        )
                    )
    report = pd.DataFrame(rows)
    for _, sub in report.groupby(["split", "selector", "model"]):
        assert sub.windows.sum() == q.sum()
        np.testing.assert_allclose(sub.changed @ sub.windows, observed[q].any(1).sum())
    report.to_csv(DEST / "switchvalue.csv", index=False)
    print(report[report.selector == "moving"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
