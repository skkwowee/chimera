"""Sensitivity of triad forecasts to simultaneous opening damage, without refitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from triad16 import C, I, J, interval, weights


def labels(live):
    n = len(live)
    with np.load(OUT / "outcomes-local.npz") as cache:
        hit = cache["damage"][:n]
        death = cache["when"][:n]
    pair = hit[:, I, J]
    tick = np.where(live[:, I] & live[:, J] & (pair > 0), pair, 999)
    first = tick.min(1, keepdims=True)
    chosen = (tick == first) & (first <= 320)
    count = chosen.sum(1)
    tied = count > 1
    r, e = np.where(chosen)
    delay = hit[r[:, None], C[e], I[e, None]]
    when = death[r[:, None], C[e]]
    valid = live[r[:, None], C[e]] & (delay > first[r]) & ((when == 0) | (when >= delay))
    earliest = np.where(valid, delay, 999).min(1, keepdims=True)
    reply = valid & (delay == earliest)
    label = np.zeros((n, 50, 4))
    label[r, e] = reply / reply.sum(1, keepdims=True).clip(min=1) / count[r, None]
    assert (label[~tied].sum((1, 2)) > 0).sum() == 683
    print(
        "Tied windows, opening links, possible replies, fractional replies",
        tied.sum(),
        count[tied].sum(),
        (label[tied].sum((1, 2)) > 0).sum(),
        label[tied].sum(),
    )
    return tied, label


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:n, -1, :, 5] > 0
    tied, shared = labels(live)
    original = shared.copy()
    original[tied] = 0
    truth = dev.win.to_numpy()
    scores = pd.read_csv(OUT / "triad.csv")
    rows = []
    for split in ("teams", "maps"):
        baseline = np.load(OUT / f"order-{split}-local.npz")["behavior"]
        data = np.load(OUT / f"triad-{split}-equal-local.npz")
        controls = {}
        assert "joint" in data.files
        joint = data["joint"]
        allies = live[:, C]
        controls["equal"] = joint.sum(2, keepdims=True) * allies / allies.sum(2, keepdims=True).clip(min=1)
        m = joint.reshape(n, 2, 5, 5, 4)
        controls["product"] = (
            m.sum(2, keepdims=True) * m.sum(4, keepdims=True) / m.sum((2, 4), keepdims=True).clip(min=1e-30)
        ).reshape(joint.shape)
        for control in ("equal", "product"):
            pred = np.load(OUT / f"triad-{split}-{control}-local.npz")["pred"]
            for tag, mask, y in (
                ("full", np.ones(n, bool), original),
                ("exclude", ~tied, original),
                ("split", np.ones(n, bool), shared),
            ):
                frame = dev[mask]
                w = weights(frame)
                tasks = {}
                if tag != "split":
                    tasks["winner"] = ((baseline - truth) ** 2, (pred - truth) ** 2)

                def loss(p, y=y):
                    diff = p - y
                    return (diff**2).sum((1, 2)) + diff.sum((1, 2)) ** 2

                tasks["reply"] = (loss(controls[control]), loss(joint))
                for task, (a, b) in tasks.items():
                    old, new = w @ a[mask], w @ b[mask]
                    if tag == "full":
                        ref = scores[
                            (scores.task == task) & (scores.split == split) & (scores.control == control)
                        ].iloc[0]
                        np.testing.assert_allclose([old, new], [ref.reference, ref.brier], atol=1e-9, rtol=0)
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            control=control,
                            handling=tag,
                            windows=mask.sum(),
                            tied=tied[mask].sum(),
                            reply_mass=y[mask].sum(),
                            reference=old,
                            brier=new,
                            **interval(frame, w, (a - b)[mask]),
                        )
                    )
    table = pd.DataFrame(rows)
    print(table.round(8).to_string(index=False))
    table.to_csv(Path(__file__).parent / "development" / "opentied.csv", index=False)


if __name__ == "__main__":
    main()
