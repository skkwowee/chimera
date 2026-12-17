"""Test shot histories in the ordered loss model with unchanged winner values."""

from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J, angles
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights
from orderparts16 import main
from perception16 import channels, peer_index
from readyorder16 import builder as readiness


def builder(h, state, full):
    base = readiness(h, state, full)["counts"]
    live = h[:, -1, :, 5] > 0
    with np.load(OUT / "fireclock-local.npz") as cache:
        bins = cache["counts"] * live[:, None, :]
        age = cache["age"]
    intensity = bins.sum(1).clip(max=12) / 12
    fresh = np.where(live & (age >= 0), np.exp(-age / 32), 0)
    totals = bins.reshape(-1, 4, 2, 5).sum(3).reshape(-1, 8) / 8
    team = np.column_stack([base, totals, (intensity > 0).reshape(-1, 2, 5).sum(2) / 5, fresh.reshape(-1, 2, 5).sum(2)])
    valid = live[:, I] & live[:, J]
    view = channels(h, True)["unimpaired"][:, 1, I, J]
    dist, aim = angles(h[:, -1])
    pressure = np.exp(-dist[:, I, J] / 1000) * aim[:, I, J] * valid

    def aligned(x, y):
        cols = []
        for z in (x, y):
            for signal in (view, pressure):
                for idx in (I, J):
                    cols.append((signal * z[:, idx]).reshape(-1, 2, 25).max(2))
        return np.column_stack([team, *cols])

    perm = peer_index(live)
    other = [np.take_along_axis(z, perm, axis=1) for z in (intensity, fresh)]
    for z, p in zip((intensity, fresh), other, strict=True):
        np.testing.assert_array_equal(np.sort(z.reshape(-1, 5)), np.sort(p.reshape(-1, 5)))
    return dict(team=team, matched=aligned(intensity, fresh), peer=aligned(*other))


def evaluate():
    dev, _, _ = load_forecasts()
    y = dev.win.to_numpy()
    w = weights(dev)
    label = np.eye(8)[sequence()[: len(dev)]]
    rows = []
    for split in ("teams", "maps"):
        data = dict(np.load(OUT / f"fireorder-{split}-local.npz"))
        data["counts"] = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        old = np.load(OUT / f"order-{split}-local.npz")
        pred = {}
        for key, q in data.items():
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-10)
            pred[key] = np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1)
        for key, ref in (
            ("team", "counts"),
            ("matched", "counts"),
            ("peer", "counts"),
            ("matched", "team"),
            ("matched", "peer"),
        ):
            for task in ("sequence", "winner"):
                if task == "sequence":
                    a, b = [((data[k] - label) ** 2).sum(1) for k in (ref, key)]
                    extra = {}
                else:
                    a, b = [(pred[k] - y) ** 2 for k in (ref, key)]
                    extra = dict(ece=score(pred[key], y, w)["ece"])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        reference=w @ a,
                        brier=w @ b,
                        **interval(dev, w, a - b),
                        **extra,
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(7).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "fireorder.csv", index=False)


if __name__ == "__main__":
    main(builder, "fireorder")
    evaluate()
