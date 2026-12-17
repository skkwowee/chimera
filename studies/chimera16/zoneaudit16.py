"""Score the existing carrier adjustment with and without a visible objective-zone flag."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    flag = np.load(OUT / "zones-local.npy", mmap_mode="r")[: len(dev)].any(2)
    label = np.load(OUT / "objective-labels-local.npy")[: len(dev), :, 0].any(1).astype(float)
    rows = []
    for split in ("teams", "maps"):
        cache = np.load(OUT / f"plantvalue-{split}-local.npz")
        ix = cache["ix"]
        ctx, true, _, avg, diff = cache["pred"].T
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][ix].astype(float)
        p = np.clip(inc + (true - avg) * diff, 0, 1)
        for sample, m in dict(flag=flag[ix, -1], outside=~flag[ix, -1], never=~flag[ix].any(1)).items():
            frame = dev.iloc[ix[m]]
            w = weights(frame)
            for task, y, a, b in [
                ("win", frame.win.to_numpy(), inc[m], p[m]),
                ("plant", label[ix[m]], ctx[m], true[m]),
            ]:
                delta = (a - y) ** 2 - (b - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        task=task,
                        n=len(y),
                        events=int(y.sum()),
                        reference=w @ ((a - y) ** 2),
                        **score(b, y, w),
                        **interval(frame, w, delta),
                    )
                )
    out = pd.DataFrame(rows)
    np.testing.assert_allclose(out.reference - out.brier, out.gain, atol=1e-12)
    out.to_csv(OUT / "zoneaudit.csv", index=False)
    print(
        out[["split", "sample", "task", "n", "events", "reference", "brier", "gain", "lower", "upper"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
