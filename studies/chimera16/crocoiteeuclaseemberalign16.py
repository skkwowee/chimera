"""Reconcile team and individual forecasts while keeping later risk at least as large as earlier risk."""

import numpy as np
from crocoiteeuclaseemberhazard16 import SPLITS, TIMES, drift, store
from scipy.special import expit, logit


def align(raw, live, want):
    # Start with the longest horizon. At shorter horizons cap each rank by the
    # smallest later risk at that rank or above, allowing changes in rank over time.
    result = np.zeros_like(raw)
    used = np.zeros_like(want)
    cap = live.astype(float)
    for h in (2, 1, 0):
        z = raw[:, :, :, h]
        order = np.argsort(z, axis=2, kind="stable")
        ordered = np.take_along_axis(cap, order, axis=2)
        ceiling = np.minimum.accumulate(ordered[:, :, ::-1], axis=2)[:, :, ::-1]
        feasible = np.zeros_like(z)
        np.put_along_axis(feasible, order, ceiling, axis=2)
        target = want[:, :, h].clip(0, feasible.sum(2))
        used[:, :, h] = target
        logits = logit(z.clip(1e-10, 1 - 1e-10))
        lo = np.full_like(target, -55.0)
        hi = -lo
        for _ in range(35):
            mid = (lo + hi) * 0.5
            mass = np.minimum(expit(logits + mid[:, :, None]), feasible).sum(2)
            low = mass < target
            lo = np.where(low, mid, lo)
            hi = np.where(low, hi, mid)
        cap = np.minimum(expit(logits + mid[:, :, None]), feasible)
        assert np.min(np.diff(np.take_along_axis(cap, order, axis=2), axis=2)) >= -1e-10
        result[:, :, :, h] = cap
    np.testing.assert_allclose(result.sum(2), used, atol=1e-8)
    assert np.diff(result, axis=3).min() >= -1e-12 and not result[~live].any()
    return result, used


def signed(raw, target, capacity):
    # Closest team totals at a requested margin, with live-player capacity constraints.
    margin = (target[:, 1] - target[:, 0]).clip(-capacity[:, 0, None], capacity[:, 1, None])
    a = ((raw.sum(1) - margin) / 2).clip(
        np.maximum(0, -margin), np.minimum(capacity[:, 0, None], capacity[:, 1, None] - margin)
    )
    return np.stack([a, a + margin], 1)


def main():
    out = {}
    with np.load(drift("slot")) as net, np.load(store("team")) as team, np.load(store("hazard")) as hazard:
        for delay in TIMES:
            k = str(delay) + "_"
            i, j = net[k + "row"], net[k + "slot"]
            n = len(team[k + "y"])
            live = np.zeros((n, 2, 5), bool)
            ix = (i, j // 5, j % 5)
            live[ix] = True
            capacity = live.sum(2)
            for split in SPLITS:
                key = k + split + "_"
                raw = np.zeros((n, 2, 5, 3))
                raw[ix] = hazard[split + "_" + k + "response"]
                own = raw.sum(2)
                for name in ("direct", "total", "react"):
                    target = team[key + name]
                    for kind, want in (("count", target), ("signed", signed(own, target, capacity))):
                        p, used = align(raw, live, want)
                        out[key + name + "_" + kind] = p[ix]
                        out[key + name + "_" + kind + "_used"] = used
                        if split == "strict":
                            bad = (abs(used - want) > 1e-7) & (capacity.sum(1) > 0)[:, None, None]
                            miss = (abs((used[:, 1] - used[:, 0]) - (target[:, 1] - target[:, 0])) > 1e-7) & (
                                capacity.sum(1) > 0
                            )[:, None]
                            print(delay, name, kind, bad.sum((0, 1)), miss.sum(0))
    np.savez(store("align"), **out)


if __name__ == "__main__":
    main()
