"""Keep the entire first-second distribution fixed when scoring delayed openings."""

import numpy as np
import pandas as pd
from firstrike16 import I, J, labels
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    w = weights(dev)
    win = dev.win.to_numpy()
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    early = labels(valid, 64)[:n]
    total = labels(valid, 192)[:n]
    full = outcomes(valid, 192)
    survived = early[:, -1] == 1
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        v = values(d, h, valid, full, split, n)
        q = np.load(OUT / f"gunearly-{split}-local.npz")["hidden"][:, :100].reshape(n, 50, 2)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - pred[:, None]
        start = np.load(OUT / f"projecthit-early-{split}-local.npz")
        later = np.load(OUT / f"projecthit-late-{split}-local.npz")
        for stage in ("early", "late", "both"):
            probs = {}
            for mode in ("speed", "forward", "reverse"):
                a = start["speed" if stage == "late" else mode]
                b = later["speed" if stage == "early" else mode]
                p = b * a[:, -1, None]
                p[:, :50] += a[:, :50]
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
                probs[mode] = p
            updated = {}
            for mode, p in probs.items():
                delta = p[:, :50] - probs["speed"][:, :50]
                updated[mode] = np.clip(pred + (delta * effect).sum(1), 0, 1)
            for mode, ref in (("forward", "speed"), ("reverse", "speed"), ("forward", "reverse")):
                for task in ("timed", "three_seconds", "round"):
                    sub = np.ones(n, bool)
                    if task == "timed":
                        if stage == "both":
                            continue
                        sample = start if stage == "early" else later
                        truth = early if stage == "early" else total
                        if stage == "late":
                            sub = survived
                        a, b = [((sample[k] - truth) ** 2).sum(1) for k in (mode, ref)]
                    elif task == "three_seconds":
                        a, b = [((probs[k] - total) ** 2).sum(1) for k in (mode, ref)]
                    else:
                        a, b = [(updated[k] - win) ** 2 for k in (mode, ref)]
                    frame = dev[sub]
                    weight = weights(frame)
                    rows.append(
                        dict(
                            split=split,
                            stage=stage,
                            task=task,
                            mode=mode,
                            control=ref,
                            n=len(frame),
                            brier=weight @ a[sub],
                            reference=weight @ b[sub],
                            ece=score(updated[mode], win, w)["ece"] if task == "round" else np.nan,
                            **interval(frame, weight, (b - a)[sub]),
                        )
                    )
    t = pd.DataFrame(rows)
    print(t[(t.split == "maps") & (t["mode"] == "forward")].to_string(index=False))
    t.to_csv(OUT / "projectscore.csv", index=False)


if __name__ == "__main__":
    main()
