"""Check hypothetical lane adherence and score carrier versus leading attacker exposure."""

import numpy as np
import pandas as pd
from forkmix16 import inputs
from forkreserve16 import evaluate
from history16 import OUT, load_forecasts, windows
from social16 import peer_index
from value16 import future


def audit(d, h, ix, c, order, cache):
    # Linked frames are used exclusively in this diagnostic.
    n = len(load_forecasts()[0])
    rows = ix[ix < n]
    j = future(windows(d, h)[0])[5][rows]
    active = j >= 0
    r = rows[active]
    a = c[: len(rows)][active]
    near = order[: len(rows), 0][active]
    j = j[active]
    np.testing.assert_array_equal(h[j, 6, a, :3], h[r, -1, a, :3])
    start = h[r, -1, a, :3]
    end = h[j, 10, a, :3]
    dist = np.linalg.norm(end - start, axis=1)
    valid = h[j, 10, a, 5] > 0
    xyz = cache["xyz"][r, :, a]
    both = np.isfinite(xyz).all((1, 2, 3))
    v = 2 * (start - h[r, -3, a, :3])
    ref = start + v * np.minimum(1, 500 / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1))
    data = []
    for label, mask in [("alive", valid & both), ("moving", valid & both & (dist >= 100))]:
        for key, p in [
            ("near", xyz[np.arange(len(r)), near, -1]),
            ("far", xyz[np.arange(len(r)), 1 - near, -1]),
            ("velocity", ref),
            ("hold", start),
        ]:
            error = np.linalg.norm(p - end, axis=1)
            data.append(
                dict(
                    sample=label,
                    model=key,
                    total=len(rows),
                    linked=len(r),
                    alive=valid.sum(),
                    windows=mask.sum(),
                    mean=error[mask].mean(),
                    median=np.median(error[mask]),
                    within150=(error[mask] < 150).mean(),
                )
            )
    pd.DataFrame(data).to_csv(OUT / "forkentryaudit.csv", index=False)


def design(d, h):
    ix, x = inputs(d, h)
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :5, 0]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    r = np.arange(len(ix))
    order = z[r, :, c].argsort(1)
    cache = np.load(OUT / "forklane-local.npz")
    audit(d, h, ix, c, order, cache)
    live = h[ix, -1, :, 5] > 0
    lead = np.where(live[:, None, :5], z[r[:, None], order], np.inf).argmin(2)
    peer = peer_index(live)[r, c]
    w = cache["watch"][ix[:, None], order]
    base = x["both"]

    def block(player, index):
        a = w[r[:, None], np.arange(2), player, :, :, index]
        return np.c_[a.any(3).mean(2), a.any(2).sum(2)]

    carrier = block(c[:, None], 1)
    front = block(lead, 1)
    return ix, dict(
        routes=base,
        carrier=np.c_[base, carrier],
        front=np.c_[base, front],
        both=np.c_[base, carrier, front],
        other=np.c_[base, block(peer[:, None], 1)],
        wall=np.c_[base, block(c[:, None], 0)],
        turn=np.c_[base, block(c[:, None], 2)],
        aim=np.c_[base, block(c[:, None], 3)],
    )


if __name__ == "__main__":
    evaluate(
        design,
        [(k, "carrier") for k in ["front", "other", "wall", "turn", "aim"]] + [("carrier", "both")],
        "forkentry.csv",
    )
