"""Use the original read for forecasting. Exact first hit, exchange and death times are labels."""

import numpy as np
from crocoiteeuclaseflintpose16 import OUT, data, read, store, vane


def first(mask):
    return np.where(mask.any(1), mask.argmax(1), 9999)


def main():
    b, d, src, n, f, a, count, route = data()
    s = read("pose", store)
    ray = read("ray", store)
    q = read("line", vane)
    i, j, h, r, tick = [s[z] for z in ("i", "j", "h", "r", "tick")]
    t = q["hit"][q["ix"]]
    with np.load(OUT / "popfire-local.npz") as z:
        rr, time, g, v, gun, kind, damage = z["events"].T

    def events(kind0, actor, target, offset=0):
        ok = (g >= 0) & (gun == 1) & (kind == kind0)
        if kind0 == 0:
            ok &= damage > 0
        if target is not None:
            ok &= v >= 0
        keys = np.sort(
            (rr[ok].astype(np.int64) * 100 + g[ok] * 10 + (0 if target is None else v[ok])) * 10**7 + time[ok]
        )
        base = (r.astype(np.int64) * 100 + actor * 10 + (0 if target is None else target)) * 10**7 + tick
        return np.minimum(9999, np.r_[keys, 10**17][np.searchsorted(keys, base + offset, "right")] - base)

    np.testing.assert_array_equal(events(0, j, h), t)
    okay = t <= 128
    row = np.flatnonzero(okay)
    impact = t[okay]
    assert ray["live"][row, impact - 1].all()
    np.testing.assert_array_equal(events(2, j, None, t - 1)[row], impact)
    assert (s["pose"][row, impact - 1, 1, 0] > s["pose"][row, impact, 1, 0]).all()
    fired = events(2, j, None)
    reverse = events(0, h, j)
    reply = events(0, h, j, t)
    returnfire = events(2, h, None, t)
    kill = events(1, j, h)
    traded = events(1, h, j, t)
    live = ray["live"]
    timeaxis = np.arange(129)
    ready = ray["ready"] & live[:, :, None]
    assert not ready[:, 0, 0].any()
    exposure = first(ready[:, :, 0])
    before = first(ready[:, :, 0] & (timeaxis < t[:, None]))
    enemy = first(ready[:, :, 1] & (timeaxis > 0))
    armed = events(2, j, None, exposure - 1)
    risk = f["delay"][i, h]
    actor = f["delay"][i, j]
    print(
        len(row),
        (before <= 128).sum(),
        (exposure <= 64).sum(),
        (ray["ready"][row, impact, 0]).sum(),
        (ray["ready"][row, impact - 1, 0]).sum(),
    )
    np.savez(
        store("events"),
        hit=t,
        fire=fired,
        reply=reply,
        reverse=reverse,
        respond=returnfire,
        kill=kill,
        counter=traded,
        death=risk,
        actor=actor,
        exposure=exposure,
        before=before,
        enemy=enemy,
        armed=armed,
    )


if __name__ == "__main__":
    main()
