"""Timing via smooth travel budgets and rival arrival races."""

import numpy as np
from crocoiteeuclaseirisclock16 import ENDS, OUT, SPLITS, data, fit, inputs, timed, torch
from crocoiteeuclaseirisclock16 import FILE as CLOCK
from crocoiteeuclaseirismotion16 import project
from scipy.special import expit

FILE = OUT / "crocoiteeuclaseirisreach-local.npz"


def designs(z, path, mask, models):
    s = path["s"][mask]
    now = z["x"][s, 4, :, :3]
    old = z["x"][s, 1, :, :3]
    point = path["point"][mask, None]
    closing = project(now - old, point - now).clip(-64, 64)
    route = path["route"][mask, 4]
    line = path["line"][mask, 4]
    live = path["live"][mask, 4]

    def travel(dist, speed, drift):
        adjusted = dist - drift * closing
        end = ENDS[None, None, :] / 64 * speed
        gap = end - adjusted[:, :, None]
        reach = expit((gap + 40) / 70)
        arrival = reach - np.concatenate([np.zeros_like(reach[:, :, :1]), reach[:, :, :-1]], 2)
        return np.stack([reach, arrival, np.minimum(gap, 0).clip(-800) / 200], 3)

    def race(v):
        moving = v[:, :, :, 0] * live[:, :, None]
        ct = moving[:, 5:].max(1)
        t = moving[:, :5]
        other = t.sum(1)[:, None] - t
        return np.stack([other, t * ct[:, None], t * other, np.broadcast_to(ct[:, None], t.shape)], 3)

    a = travel(line, 230, 0)
    b = travel(route, 230, 0)
    c = travel(route, 230, 2)
    fixed = timed(models["move"][mask], "constant")
    basic = timed(models["face"][mask], "constant")

    def combine(base, *extra):
        return np.concatenate([base] + [v[:, :5].reshape(len(s), 20, -1) for v in extra], 2)

    return dict(
        line=combine(fixed, a),
        nav=combine(fixed, b),
        both=combine(fixed, a, b),
        drift=combine(fixed, a, b, c),
        race=combine(fixed, a, b, c, race(c)),
        static=combine(basic, a, b),
        slow=combine(fixed, travel(route, 120, 0)),
        fast=combine(fixed, travel(route, 420, 0)),
        shuffled=combine(fixed, b[:, :, ::-1]),
        # Identical candidate time features in every bin control for nonlinear distance.
        pooled=combine(fixed, np.repeat(b.mean(2, keepdims=True), 4, 2)),
    )


def main():
    b, z, d, active, path = data()
    mask, live, y, models = inputs(z, path, 0)
    with np.load(CLOCK) as f:
        label = f["y"]
        np.testing.assert_array_equal(f["ix"], np.flatnonzero(mask))
    design = designs(z, path, mask, models)
    options = np.repeat(live[mask], 4, axis=1)
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, active][:, mask]
        te = b[split + "_te"][:, active][:, mask]
        for key, v in design.items():
            p = fit(v, options, label.reshape(len(options), 20), tr, te, penalty=5)
            out[split + "_" + key] = p.reshape(label.shape)
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
