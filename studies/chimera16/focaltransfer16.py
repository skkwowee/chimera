"""Transport direction and complete tactical changes to the full benchmark.

For a T and CT, hold the predicted probability of their being first and
the two downstream values fixed. Compute the win probability shift due
to the estimated direction of their fight. These signed contributions
add exactly and never condition on the realized pair. Compare this to a
full preplant update and slope controls. Use half logit changes, original
weights and untouched endpoints. Development comparisons are post hoc.
"""

import numpy as np
import pandas as pd
from braidblend16 import path as benchmark
from braidwin16 import update
from edgepick16 import sides
from firstrike16 import I, J
from focalangle16 import predictions
from focalprice16 import SPLITS, forecast
from gapfresh16 import rotate
from gaplift16 import references
from history16 import OUT, development
from order16 import weights
from pressmatch16 import compare
from reticledir16 import joint
from strandgrid16 import grid


def layout(g, r):
    live = g["live"][r]
    valid = live[:, I] & live[:, J]
    ray = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[r, -2:][:, :, I, J].any(3) & valid[:, None]
    with np.load(OUT / "pastview-local.npz") as f:
        seen = f["possible"][r, -1][:, I, J] & valid
        smoke = f["smoke"][r, -1][:, I, J] & valid
        flash = (f["flash"][r, -1][:, I] > 0) & valid
    ready = (g["state"][r, :, 6] > 0)[:, I]

    def both(v):
        a, b = sides(v)
        return a | b

    current = both(ray[:, 1])
    before = both(ray[:, 0])
    np.testing.assert_array_equal(current.any(1), ~g["hidden"][r])
    return dict(
        ray=current,
        prior=before,
        new=current & ~before,
        held=current & before,
        sight=both(seen),
        ready=both(seen & ready),
        smoke=both(ray[:, 1] & smoke),
        flash=both(ray[:, 1] & flash),
    )


def contributions(z, models):
    p = z["pressure"]
    first = sum(sides(p[:, :50]))
    left, right = sides(z["values"][:, :50])
    price = (left - right) * first
    total = forecast(p, z["values"])
    shifts = {}
    for key, who in models.items():
        shifts[key] = price * (who - models["move"])
        value = forecast(joint(p, who), z["values"])
        np.testing.assert_allclose(value - total, (price * (who - models["support"])).sum(1), atol=1e-9)
    return first, price, total, shifts


def test(split, d, g):
    z, models = predictions(split)
    r = z["r"]
    phase = layout(g, r)
    ray = phase["ray"].any(1)
    first, price, full, shifts = contributions(z, models)
    move = full - shifts["support"].sum(1)
    with np.load(benchmark(split)) as f:
        use = f["use"]
        anchor = f["wide"][use]
        np.testing.assert_allclose(f["pressure"][r], full, atol=2e-7)
    np.testing.assert_array_equal(np.flatnonzero(use & ~g["post"]), r)
    ix = np.searchsorted(np.flatnonzero(use), r)
    frame = d.iloc[use]
    y = frame.win.to_numpy()
    w = weights(frame)
    ref = dict(wide=anchor)
    if split in ["teams", "maps"]:
        ref.update(references(split, y, w))
    q = np.arange(len(r))[:, None]
    peer = rotate(g["live"][r])
    perm = 5 * peer[:, I[:25]] + peer[:, J[:25]] % 5
    pool = {"full": (z["wide"], full, ray), "stale": (z["wide"], full, phase["prior"].any(1))}
    for k in ["sight", "ready", "new", "held"]:
        pool[k] = (z["wide"], full, phase[k].any(1))
    pool["unseen"] = (z["wide"], full, ray & ~phase["sight"].any(1))
    pool["only_new"] = (z["wide"], full, ray & ~phase["held"].any(1))
    pool["without_direction"] = (z["wide"], move, ray)
    pool["direction"] = (move, full, ray)
    pool["direction_all"] = (move, full, r >= 0)
    pool["reverse"] = (move, move - shifts["support"].sum(1), ray)
    for key in ["now", "prior", "peer", "cues", "dry"]:
        pool["pose_" + key] = (move, move + shifts[key].sum(1), ray)
    diff = shifts["support"]
    for k, mask in [
        ("exact", phase["ray"]),
        ("lag", phase["prior"]),
        ("swap", phase["ray"][q, perm]),
        ("visible", phase["sight"]),
        ("outside", ~phase["ray"]),
    ]:
        pool["edge_" + k] = (move, move + (diff * mask).sum(1), ray)
    # Replace the outcome likelihood only for eligible clocks. Explicitly
    # clip the reflected sensitivity at the boundary of a probability.
    for k, (a, b, _) in pool.items():
        if k != "reverse":
            assert np.all((a > 0) & (a < 1) & (b > 0) & (b < 1))
    rows = []
    for label, p in ref.items():
        pred = dict(base=p)
        for key, (a, b, mask) in pool.items():
            val = p.copy()
            q = update(p[ix], b.clip(1e-10, 1 - 1e-10), a)
            q[a == b] = p[ix][a == b]
            val[ix[mask]] = q[mask]
            pred[key] = val
        pairs = [("base", key) for key in pool] + [
            (k, "full") for k in ["stale", "sight", "direction", "without_direction"]
        ]
        pairs += [(k, "edge_exact") for k in ["edge_lag", "edge_swap", "edge_outside"]]
        pairs += [("pose_peer", "pose_now"), ("pose_prior", "pose_now")]
        for control, key in pairs:
            a, b = pred[control], pred[key]
            rows.append(
                dict(
                    split=split,
                    anchor=label,
                    ref=control,
                    model=key,
                    changed=(abs(a - b) > 1e-12).sum(),
                    **compare(frame, y, a, b, w),
                )
            )
    return rows


def main():
    d = development()[0]
    g = grid()
    rows = []
    for split in SPLITS:
        rows += test(split, d, g)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "focaltransfer.csv", index=False)
    print(
        df.query("anchor=='candidate' and split=='maps'")[
            ["ref", "model", "changed", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
