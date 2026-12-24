"""Estimate how hard it is to replace a defender on the same approach."""

import numpy as np
from crocoiteeuclaselumenrisk16 import rotate
from crocoiteeuclasenorthnav16 import store


def coverage(z):
    ok = z["valid"][:, :5, :, :, None] if z["valid"].ndim == 4 else z["valid"][:, :5, :, None, None]
    gaze = z["cone"][:, :5, :, :, 5:]
    seen = z["ray"][:, :5, :, :, 5:]
    raw = z["raw"][:, :5, :, :, 5:]
    age = np.exp(-z["age"][:, None, None, None, None] / 128)
    clear = 1 - (z["remain"][:, None, None, None, 5:] / 2).clip(0, 1)
    ready = ((z["x"][:, 2, 5:, 8] > 0) & (z["x"][:, 2, 5:, 9] == 0))[:, None, None, None]
    race = np.exp(-(z["lane"] - np.array([150, 350, 600])[None, None, None, :, None]).clip(0) / 600)

    # Contact pressure from each named defender at three hypothetical waypoints.
    def reduce(v):
        return (v * ok).mean(3)

    return dict(
        arrive=reduce(race),
        wall=reduce(raw * 1.0),
        smoke=reduce(seen * 1.0),
        face=reduce(seen * gaze),
        guard=reduce(1 - (1 - race) * (1 - seen * gaze * clear * ready * age)),
    )


def top(x, axis):
    v = np.partition(x, -2, axis=axis)
    return np.take(v, -1, axis=axis), np.take(v, -2, axis=axis)


def summarize(site, guard, live):
    # [read, player, site]. Keep the ordering anonymous when pooling.
    a = site * live[:, :, None]
    t, c = a[:, :5], a[:, 5:]
    best, backup = top(t, 1)
    defend, second = top(c, 1)
    diff = best - defend
    open1, open2 = top(guard * live[:, None, None, 5:], 3)
    access = t * (1 - open1)
    free, relief = top(access, 1)
    gap = t * (open1 - open2)
    return np.stack(
        [best, backup, defend, second, diff, t.sum(1), c.sum(1), free, relief, access.sum(1), gap.max(1), gap.sum(1)], 2
    )


def permute(z, guard):
    # Hold route, attackers, and the collection of defender scores fixed.
    perm = rotate(z["live"])[:, 5:] - 5
    return np.take_along_axis(guard, perm[:, None, None, :], 3)


def access(z):
    site = np.exp(-z["dist"][:, 1, :, :, 0] / 850)
    old = np.exp(-z["dist"][:, 0, :, :, 0] / 850)
    line = np.exp(-z["dist"][:, 1, :, :, 1] / 850)
    live = z["live"]
    guard = coverage(z)
    empty = np.zeros_like(guard["guard"])
    current = summarize(site, empty, live)[:, :, :7]
    pre = summarize(old, empty, live)[:, :, :7]
    straight = summarize(line, empty, live)[:, :, :7]
    yield "line", straight
    yield "site", current
    yield "move", np.concatenate([current, current - pre], 2)
    for name, a in guard.items():
        yield name, summarize(site, a, live)
    yield "other", summarize(site, guard["guard"][:, :, ::-1], live)
    # Assign each route's defender scores to another attacker.
    alt = rotate(live)[:, :5]
    fake = np.take_along_axis(guard["guard"], alt[:, :, None, None], 1)
    yield "rotate", summarize(site, fake, live)
    hp = z["state"][:, :, 0]
    gear = z["state"][:, :, 1]
    weight = 0.5 + 0.25 * hp + 0.25 * gear.clip(0, 1.5)
    yield "equip", summarize(site * weight[:, :, None], guard["guard"], live)
    activity = z["act"][:, :, 4:8]

    def totals(q):
        v = q[:, :, None, :] * site[:, :, :, None]
        return np.concatenate([v[:, :5].max(1), v[:, 5:].max(1)], 2)

    yield "cue", np.concatenate([summarize(site, guard["guard"], live), totals(activity)], 2)
    yield (
        "wrong",
        np.concatenate(
            [summarize(site, guard["guard"], live), totals(activity[np.arange(len(live))[:, None], rotate(live)])], 2
        ),
    )


def main():
    with np.load(store("nav")) as f:
        z = dict(f)
    d = dict(access(z))
    assert all(np.isfinite(x).all() for x in d.values())
    print(z["live"].sum(), (z["valid"] & z["live"][:, :, None]).sum(), z["ray"].sum())
    np.savez(store("field"), **d)


if __name__ == "__main__":
    main()
