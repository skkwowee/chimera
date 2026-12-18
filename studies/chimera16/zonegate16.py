"""Development-only preplant correction outside the observed bomb zone.

Every gate uses only forecast-time data. Each row scores the entire development
population with predictions changed only under its gate. Future timing rows
decompose the outside gain retrospectively and never select forecasts.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from plantvalue16 import future_plant


def main():
    dev = load_forecasts()[0]
    d, h, _, _ = development()
    n = len(dev)
    w = weights(dev)
    y = dev.win.to_numpy()
    np.testing.assert_array_equal(y, d.win[:n])
    prior = np.load(OUT / "priorzone-local.npz")
    ok = prior["source"][:n] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :5, 0]
    assert (inv[ok].sum(1) == 1).all() and not h[:n, -1, 0, 13][ok].any()
    assert (prior["source"][:n] < dev["round"].to_numpy()).all()
    route = prior["dist"][np.arange(n), -1, inv.argmax(1), 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:n].any(2)
    outside = ok & ~zone[:, -1]
    sec = dev.seconds.to_numpy()
    gates = {"eligible": ok, "outside": outside, "never_flagged_8s": ok & ~zone.any(1)}
    for prefix, x, edges in (("route", route, [350, 650, 1200]), ("elapsed", sec, [40, 80, 100])):
        masks = np.digitize(x, edges, right=True)
        for i, (lo, hi) in enumerate(zip(["min", *edges], [*edges, "max"], strict=True)):
            gates[f"{prefix}_{lo}_{hi}"] = outside & (masks == i)
    # Retrospective accounting only.
    delay = np.load(OUT / "objective-labels-local.npy")[:n, :, 0].max(1)
    later = future_plant(d)[:n].astype(bool)
    timing = np.select(
        [(delay > 0) & (delay <= 192), delay > 192, later], ["0_3", "3_5", "5_10"], default="none_10"
    )
    ref = pd.read_csv(OUT / "zonepush.csv")
    rows = []
    for split in ("maps", "teams"):
        cache = np.load(OUT / f"zonepush-{split}-local.npz")
        np.testing.assert_array_equal(cache["ix"], np.flatnonzero(ok))
        old = np.load(OUT / f"fallcredit-{split}-local.npz")["pred"]
        baseline = score(old, y, w)
        for mode, control in (("position", "base"), ("motion", "base"), ("motion", "direct")):
            change = (cache[mode] - cache[control]) * cache["effect"]
            for label, mask in gates.items():
                p = old.copy()
                p[mask] = np.clip(old[mask] + change[mask], 0, 1)
                delta = (old - y) ** 2 - (p - y) ** 2
                metrics = score(p, y, w)
                stats = interval(dev, w, delta)
                if label == "eligible":
                    published = ref[
                        (ref.split == split) & (ref.task == "win") & (ref["mode"] == mode) & (ref.control == control)
                    ]
                    np.testing.assert_allclose(stats["gain"], published.gain.item(), atol=1e-12, rtol=0)
                record = dict(split=split, mode=mode, control=control, gate=label)
                rows.append(
                    dict(
                        **record,
                        timing="all",
                        windows=n,
                        selected=mask.sum(),
                        reference=baseline["brier"],
                        reference_ece=baseline["ece"],
                        brier=metrics["brier"],
                        ece=metrics["ece"],
                        contribution=w @ delta,
                        **stats,
                    )
                )
                if label == "outside":
                    for key in ("0_3", "3_5", "5_10", "none_10"):
                        m = mask & (timing == key)
                        rows.append(dict(**record, timing=key, selected=m.sum(), contribution=w[m] @ delta[m]))
                    np.testing.assert_allclose(sum(r["contribution"] for r in rows[-4:]), stats["gain"], atol=1e-12)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "zonegate.csv", index=False)
    print(out[(out.gate == "outside") & (out.timing == "all")].to_string(index=False))
    cols = ["split", "gate", "timing", "selected", "contribution"]
    print(out.loc[out["mode"] == "position", cols].to_string(index=False))


if __name__ == "__main__":
    main()
