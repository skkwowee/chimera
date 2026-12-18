"""Fix each window's firepool hit mass and test the conditional pair distribution.

Subsets use only the current cut. A visible window has a live opposing pair
passing the geometric sight, smoke and flash checks. A smoke-aligned window
has a live opposing ray intersecting smoke within five degrees, regardless
of walls. Subsets overlap across dimensions. full_gain uses the original
series/round weights to identify contributions to the full comparison.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from firstrike16 import I, J
from gunrace16 import outcomes
from gunvalue16 import values
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights


def rescale(q, old):
    p = q * old.sum(1, keepdims=True) / q.sum(1, keepdims=True).clip(min=1e-30)
    np.testing.assert_allclose(p.sum(1), old.sum(1), atol=1e-12, rtol=0)
    return p


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    full = outcomes(valid)
    view = np.load(OUT / "pastview-local.npz")
    seen = (view["possible"][:n, -1, I, J] & valid[:n]).any(1)
    smoke = (view["smoke"][:n, -1, I, J] & valid[:n] & (degrees(h[:n, -1])[:, I, J] <= 5)).any(1)
    groups = dict(all=np.ones(n, bool), visible=seen, not_visible=~seen, smoke_aligned=smoke, no_smoke_alignment=~smoke)
    groups.update({name: dev["map"].to_numpy() == name for name in sorted(dev["map"].unique())})
    w = weights(dev)
    y = dev.win.to_numpy()
    checks = pd.read_csv(OUT / "gunparts.csv")
    rows = []
    for split in ("teams", "maps"):
        pred = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        old = np.load(OUT / f"firepool-{split}-local.npz")["joint"][:, :50]
        pool = np.load(OUT / f"gunpool-{split}-local.npz")
        q = np.load(OUT / f"gunrace-{split}-local.npz")["split"][:, :100].reshape(n, 50, 2)
        v = values(d, h, valid, full, split, n)
        effect = (v * q / q.sum(2, keepdims=True).clip(min=1e-30)).sum(2) - pred[:, None]

        def forecast(p, old=old, pred=pred, effect=effect):
            return np.clip(pred + ((p - old) * effect).sum(1), 0, 1)

        actual = pool["hidden"][:, :50]
        peer = pool["peer"][:, :50]
        fixed = forecast(rescale(actual, old))
        rotated = forecast(rescale(peer, old))
        for mode, p, b in (
            ("full", forecast(actual), pred),
            ("assignment", forecast(actual), forecast(peer)),
            ("fixed_rate", fixed, pred),
            ("fixed_assignment", fixed, rotated),
        ):
            gain = (b - y) ** 2 - (p - y) ** 2
            if mode in ("full", "assignment"):
                ref = checks[(checks.split == split) & (checks["mode"] == mode)].iloc[0]
                np.testing.assert_allclose(w @ gain, ref.gain, atol=1e-12, rtol=0)
            for group, mask in groups.items():
                frame = dev[mask]
                weight = weights(frame)
                stats = score(p[mask], y[mask], weight)
                by = pd.Series(gain[mask] * weight).groupby(frame.series.to_numpy()).sum()
                boot = interval(frame, weight, gain[mask]) if len(by) == 16 else {}
                rows.append(
                    dict(
                        split=split,
                        mode=mode,
                        group=group,
                        windows=len(frame),
                        series=len(by),
                        reference=weight @ ((b[mask] - y[mask]) ** 2),
                        brier=stats["brier"],
                        ece=stats["ece"],
                        gain=weight @ gain[mask],
                        full_gain=w[mask] @ gain[mask],
                        improved=(by > 0).sum(),
                        lower=boot.get("lower"),
                        upper=boot.get("upper"),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    for _, g in t.groupby(["split", "mode"]):
        z = g.set_index("group").full_gain
        for partition in (["visible", "not_visible"], ["smoke_aligned", "no_smoke_alignment"], dev["map"].unique()):
            np.testing.assert_allclose(z.loc[partition].sum(), z["all"], atol=1e-12)
    print(
        t[(t["mode"] == "fixed_rate") | ((t["mode"] == "fixed_assignment") & (t.group == "all"))]
        .round(7)
        .to_string(index=False)
    )
    t.to_csv(Path(__file__).with_name("development") / "gunaudit.csv", index=False)


if __name__ == "__main__":
    main()
