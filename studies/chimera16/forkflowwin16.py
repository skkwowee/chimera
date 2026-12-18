"""Test one-second projected mutual exposure and unmatched threats to the carrier."""

import numpy as np
import pandas as pd
from forkmix16 import inputs
from forkreserve16 import evaluate
from history16 import OUT, load_forecasts
from social16 import peer_index


def design(d, h):
    ix, x = inputs(d, h)
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    r = np.arange(len(ix))
    live = h[ix, -1, :, 5] > 0
    peer = peer_index(live)[:, 5:] - 5
    flow = np.load(OUT / "forkflow-local.npy", mmap_mode="r")[ix]
    past = np.load(OUT / "pastview-local.npz")["possible"][ix, -1]
    base = x["both"]

    def exposure(attack, defend, rotate=False):
        # CT by T and T by CT. A helper must see the CT threatening the carrier.
        threat = defend[r, :, c]
        helper = attack.copy()
        helper[r, c] = False
        reply = helper.any(1)
        if rotate:
            reply = np.take_along_axis(reply, peer, 1)
        return np.c_[
            attack.sum((1, 2)),
            defend.sum((1, 2)),
            threat.sum(1),
            reply.sum(1),
            (threat & ~reply).sum(1),
            (attack & defend.transpose(0, 2, 1)).sum((1, 2)),
        ]

    def pairs(v):
        z = v.reshape(len(ix), 10, 5)
        return z[:, :5], z[:, 5:]

    current = np.c_[base, exposure(past[:, :5, 5:], past[:, 5:, :5])]
    fields = dict(routes=base, current=current)
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    delay = damage[ix, 5:, c]
    observed = (delay > 0) & (delay <= 128)
    test = (ix < len(load_forecasts()[0]))[:, None] & live[:, 5:]
    hidden = ~past[r, 5:, c]
    rows = []
    for name, t, k in [
        ("actual", 2, 1),
        ("reverse", 3, 1),
        ("aim", 2, 2),
        ("wall", 2, 0),
        ("fixed", 0, 1),
        ("guard", 1, 1),
    ]:
        a, b = pairs(flow[:, :, t, :2, k].any(2))
        fields[name] = np.c_[current, exposure(a, b)]
        if name == "actual":
            fields["rotate"] = np.c_[current, exposure(a, b, True)]
        for label, m in [("all", test), ("hidden", test & hidden)]:
            seen = b[r, :, c] & m
            rows.append(
                dict(
                    model=name,
                    scope=label,
                    pairs=m.sum(),
                    positive=(m & observed).sum(),
                    exposed=seen.sum(),
                    hits=(seen & observed).sum(),
                    unexposed_hits=(~seen & m & observed).sum(),
                )
            )
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[ix, :, :, :2]
    for name, k in [("grid", 0), ("back_grid", 1)]:
        a, b = pairs(grid[:, :, k].mean((3, 4)).max(2))
        threat = b[r, :, c]
        helper = a.copy()
        helper[r, c] = 0
        reply = helper.max(1)
        fields[name] = np.c_[
            current,
            a.sum((1, 2)),
            b.sum((1, 2)),
            threat.sum(1),
            reply.sum(1),
            (threat * (1 - reply)).sum(1),
            (a * b.transpose(0, 2, 1)).sum((1, 2)),
        ]
    pd.DataFrame(rows).to_csv(OUT / "forkflowaudit.csv", index=False)
    return ix, fields


if __name__ == "__main__":
    evaluate(
        design,
        [(k, "actual") for k in ("current", "rotate", "fixed", "guard", "wall", "aim", "reverse")]
        + [("current", "grid"), ("back_grid", "grid")],
        "forkflowwin.csv",
    )
