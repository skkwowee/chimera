"""Paired comparisons for early objective anticipation."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from plantvalue16 import future_plant

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    goals = future_plant(d)
    rows = []
    for split in ("teams", "maps"):
        scores = {}
        for key in ("escort", "laterplant", "reverseescort"):
            cache = np.load(OUT / f"{key}-{split}-local.npz")
            if key == "escort":
                ix = cache["ix"]
            np.testing.assert_array_equal(ix, cache["ix"])
            _, actual, _, avg, contrast = cache["pred"].T
            inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"][ix]
            scores[key] = dict(plant=actual, win=(inc + (actual - avg) * contrast).clip(0, 1))
        for sample, mask in dict(all=np.ones(len(ix), bool), ten=(h[ix, -1, :, 5] > 0).all(1)).items():
            frame = dev.iloc[ix[mask]]
            w = weights(frame)
            for task, y in dict(plant=goals[ix], win=dev.win.to_numpy()[ix]).items():
                new = ((scores["escort"][task] - y) ** 2)[mask]
                for key in ("laterplant", "reverseescort"):
                    old = ((scores[key][task] - y) ** 2)[mask]
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            n=len(frame),
                            task=task,
                            control=key,
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.gain, t.reference - t.brier, atol=1e-12)
    t.to_csv(OUT / "escortcheck.csv", index=False)
    print(t.round(7).to_string(index=False))


if __name__ == "__main__":
    main()
