"""Propagate changes in first-damage probabilities through fixed elimination and round forecasts."""

import numpy as np
import pandas as pd
from cuecheck16 import devlinks
from history16 import OUT, development, load_forecasts

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    s = devlinks(dev)[:, -1]
    seen = s.any(1)
    flagged = seen.any(1)
    truth = np.load(OUT / "outcomes-local.npz")
    dead = truth["when"][:n] > 0
    ticks = np.where(valid & (truth["damage"][:n] > 0), truth["damage"][:n], 321)
    lead = (ticks == ticks.min(1, keepdims=True)) & (ticks < 321)
    target = lead / lead.sum(1, keepdims=True).clip(min=1)
    y = dev.win.to_numpy(float)
    rows = []
    for split in ("teams", "maps"):
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        p = raw[..., :10] * valid
        severity = raw[..., 10:20]
        base = (p * severity).sum(2)
        np.testing.assert_allclose(base * live, raw[..., 20] * live, atol=2e-6)
        race = raw[..., 21] * live
        rest = raw[:, :, 0, 22]
        original = (race * raw[..., 23]).sum(2) + rest * raw[:, :, 0, 24]
        np.testing.assert_allclose(original, np.load(OUT / f"full-{split}-parts.npz")["person"], atol=3e-6)
        inc = np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"].astype(float)
        total = p.sum(2, keepdims=True)
        # Vary the total chance of damage separately from the conditional attacker distribution.
        adjusted = p * (1 + s)
        same = adjusted * total / adjusted.sum(2, keepdims=True).clip(min=1e-14)
        np.testing.assert_allclose(same.sum(2), total.squeeze(2), atol=1e-12)
        ratio = (1 + seen[:, None, :]) / (1 + total * seen[:, None, :])
        predictions = {}
        shifts = {}
        for key, q in dict(base=p, shared=p * ratio, assignment=same, both=same * ratio).items():
            risk = (q * severity).sum(2)

            def odds(z):
                return z / (1 - z).clip(min=1e-7)

            factor = np.divide(odds(risk), odds(base), out=np.ones_like(base), where=base > 0)
            first = race * factor
            revised = ((first * raw[..., 23]).sum(2) + rest * raw[:, :, 0, 24]) / (first.sum(2) + rest)
            correction = np.where(flagged, (revised - original).mean(0), 0)
            shifts[key] = correction
            win = np.clip(inc + correction, 0, 1)
            if key == "base":
                np.testing.assert_allclose(win, inc, atol=2e-6)
                win = inc
            diff = q.mean(0) - target
            damage = (diff**2).sum(1) + diff.sum(1) ** 2
            death = (risk.mean(0) - dead) ** 2

            def avg(v):
                return (v * seen).sum(1) / seen.sum(1).clip(min=1)

            predictions[key] = dict(damage=avg(damage), death=avg(death), win=(win - y) ** 2)
        np.savez(OUT / f"spotpath-{split}-local.npz", **shifts)
        for sample, mask in dict(flagged=flagged, all=np.ones(n, bool)).items():
            frame = dev[mask]
            w = weights(frame)
            for a, b in [("base", "shared"), ("base", "assignment"), ("shared", "both"), ("base", "both")]:
                for task in ["win"] if sample == "all" else ["damage", "death", "win"]:
                    old = predictions[a][task][mask]
                    new = predictions[b][task][mask]
                    rows.append(
                        dict(
                            split=split,
                            sample=sample,
                            n=len(frame),
                            task=task,
                            control=a,
                            recipe=b,
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t[t.split == "maps"].round(7).to_string(index=False))
    t.to_csv(OUT / "spotpath.csv", index=False)


if __name__ == "__main__":
    main()
