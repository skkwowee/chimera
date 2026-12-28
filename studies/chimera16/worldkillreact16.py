"""Matched survivor forecasts after an observed gun kill. Development only."""

from functools import partial

import numpy as np
from competition16 import degrees
from crocoitefeedraw16 import OFF, ROOT
from worldkillrays16 import elapsed, main, rays, trigger


def select(
    d,
    r,
    log,
    tick,
    start,
    shooter,
    lost,
    keep,
    wait,
    target,
    b,
    *,
    delay=16,
    extension=None,
    with_middle=False,
    with_past=False,
):
    trade = (target.astype(bool) & (b == shooter[:, None])).any(1)
    event = target.any(1)

    def drop(name, mask):
        x = keep & mask
        print(name, x.sum(), "events", event[x].sum(), "trades", trade[x].sum(), flush=True)
        keep[x] = False

    print("initial", keep.sum(), trade.sum(), flush=True)
    dead = np.zeros_like(keep)
    for n in np.flatnonzero(keep):
        lo, hi = np.searchsorted(log[:, 0], [r[n], r[n] + 1])
        stamp, kind = log[lo:hi, 1], log[lo:hi, 5]
        dead[n] = np.any((kind == 1) & (stamp > tick[n]) & (stamp <= tick[n] + delay))
    assert dead[event & (wait <= delay)].all()
    drop("death by forecast", dead)
    drop("horizon exhausted", start + delay >= 160)
    matched = np.zeros_like(keep)
    inactive = np.zeros_like(keep)
    valid = np.zeros_like(keep)
    pairs = {}
    offsets = [
        np.flatnonzero(x == OFF).item()
        for x in sorted({0, 8, delay} | ({16, 24} if with_middle and delay == 32 else set()))
    ]
    if with_past:
        assert with_middle and delay in (8, 16)
        offsets.append(np.flatnonzero(OFF == -16).item())
    for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        if not keep[ids].any():
            continue
        with np.load(ROOT / f"{series}_{demo}.npz") as z:
            lookup = {key: m for m, key in enumerate(zip(z["r"], z["t"], z["p"], z["w"], strict=True))}
            end, plant = z["remaining"], z["plant"]
            x = z["x"][:, offsets]
            for n in ids[keep[ids]]:
                loc = lookup.get((r[n], tick[n], shooter[n], lost[n]))
                if loc is None:
                    continue
                matched[n] = True
                inactive[n] = end[loc] <= delay or plant[loc] <= tick[n] + delay
                old, new = x[loc][[0, -2 if with_past else -1]]
                live = old[:, 5] > 0
                valid[n] = live.sum() == 8 and np.array_equal(live, new[:, 5] > 0)
                pairs[n] = x[loc].copy()
    drop("unmatched", ~matched)
    drop("round ended or planted", inactive)
    drop("invalid survivors", ~valid)
    poses = np.stack([pairs[n] for n in np.flatnonzero(keep)], axis=1)
    if with_past:
        extension = partial(extension, past=poses[-1])
        poses = poses[:-1]
    if with_middle:
        assert delay in (8, 16, 32) and extension is not None
        extension = partial(extension, d, poses[1], **({"extra": poses[2:4]} if delay == 32 else {}))
    return (
        keep,
        delay,
        partial(
            update,
            poses[0],
            poses[-1],
            delay,
            middle=poses[1] if delay > 8 else None,
            extension=partial(extension, log) if extension else None,
        ),
    )


def update(
    old,
    new,
    delay,
    d,
    r,
    q,
    tick,
    shooter,
    lost,
    state,
    peer,
    u,
    i,
    j,
    clear,
    features,
    base,
    *,
    middle=None,
    extension=None,
):
    live = old[:, :, 5] > 0
    check = np.zeros_like(live)
    check[u, i] = True
    np.testing.assert_array_equal(check, live)
    frame, age = elapsed(d, r, tick + delay)

    def visibility(x, clock):
        wall, smoke = rays(frame, x, clock / 64)
        return wall & ~smoke & (x[:, :, 14, None] < 0.1)

    start = visibility(old, age - delay)
    end = visibility(new, age)

    def design(position, angles, mask):
        body = position.copy()
        body[:, :, 3:5] = angles
        aim = np.exp(-degrees(body) / 16)
        z = features["refresh"].copy()
        z[:, 16] = np.exp(-np.linalg.norm(body[u, i, :3] - body[u, j, :3], axis=1) / 600)
        z[:, 17] = mask[u, i, j]
        z[:, 18] = mask[u, j, i]
        z[:, 19] = aim[u, i, j]
        z[:, 20] = z[:, 17] * z[:, 19]
        z[:, 21] = z[:, 18] * aim[u, j, i]
        z[:, 31] = z[:, 30] * z[:, 19]
        return z

    a, b = old[:, :, 3:5], new[:, :, 3:5]
    diff = (b - a + 180) % 360 - 180
    wrong = a + diff[q[:, None], peer]
    wrong[:, :, 1] = wrong[:, :, 1].clip(-89, 89)
    assert (peer[u, i] != i).all()
    leader = np.arange(10) == shooter[:, None]
    foe = np.arange(10) // 5 != shooter[:, None] // 5
    bank = {k: features[k] for k in ("refresh", "updated", "frozen")}
    bank.update(
        origin=design(old, a, start),
        reaction=design(new, b, end),
        position=design(new, a, end),
        aim=design(old, b, start),
        wrong=design(new, wrong, end),
        stale=design(new, b, start),
    )
    for name, mask in [("killer", leader), ("responders", foe), ("support", ~leader & ~foe)]:
        bank[name] = design(new, np.where(mask[:, :, None], b, a), end)
    summary = np.zeros((len(q), 8))
    np.maximum.at(summary, u, np.c_[bank["origin"][:, [17, 18, 20, 21]], bank["reaction"][:, [17, 18, 20, 21]]])
    tests = (
        [("reaction", k) for k in ("origin", "position", "aim", "wrong", "stale", "killer", "responders", "support")]
        + [(k, "position") for k in ("killer", "responders", "support")]
        + [("position", "origin"), ("aim", "origin")]
    )
    values = [("reaction", "direct"), ("reaction", "origin"), ("origin", "direct")]
    if extension is not None:
        return extension(old, new, delay, r, q, tick, shooter, peer, u, i, j, bank, np.c_[base, summary])
    if middle is not None:
        np.testing.assert_array_equal(middle[:, :, 5] > 0, live)
        bank["early"] = design(middle, middle[:, :, 3:5], visibility(middle, age - delay + 8))
        tests.extend([("early", "origin"), ("reaction", "early")])
    return bank, np.c_[base, summary], tests, values


if __name__ == "__main__":
    for delay, name in [(8, "worldkillquick16"), (16, "worldkillreact16")]:
        main(partial(trigger, landmark=partial(select, delay=delay), output=name), edges=True)
