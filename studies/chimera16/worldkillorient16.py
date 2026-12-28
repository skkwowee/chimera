"""Hidden emitter alignment in survivors at +16 or +32. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldkillcue16 import OUT, cues, main, select, trigger
from worldkillrays16 import elapsed, rays


def wrap(d, mid, log, old, new, delay, r, q, tick, *args, extra=None):
    np.testing.assert_array_equal(mid[:, :, 5] > 0, old[:, :, 5] > 0)
    frame, age = elapsed(d, r, tick + 8)
    wall, smoke = rays(frame, mid, age / 64)
    with np.load(OUT / "demosound-local.npz") as f:
        audio = f["available"][r].astype(bool)
    later = None
    if extra is not None:
        assert delay == 32 and len(extra) == 2
        blocked = np.ones_like(wall, dtype=bool)
        for offset, x in zip((16, 24, 32), [*extra, new], strict=True):
            np.testing.assert_array_equal(x[:, :, 5] > 0, old[:, :, 5] > 0)
            w, s = rays(frame, x, (age + offset - 8) / 64)
            blocked &= (~w | s) & (x[:, :, 14, None] < 0.1)
        later = (extra[0], blocked)
    return cues(
        log,
        old,
        new,
        delay,
        r,
        q,
        tick,
        *args,
        extension=partial(orient, frame.series.to_numpy(), audio, old, mid, new, wall & ~smoke, later=later),
        cutoff=8,
    )


def orient(
    series, audio, old, mid, new, clear, features, context, shooter, u, i, j, swap, encode, early, late, *, later=None
):
    # Fix both locations at +8. Turn toward the bearing reduces absolute yaw error.
    def wrap(x):
        return (x + 180) % 360 - 180

    delta = mid[u, j, :3] - mid[u, i, :3]
    dist = np.linalg.norm(delta, axis=1)
    bearing = np.rad2deg(np.arctan2(delta[:, 1], delta[:, 0]))
    err = wrap(bearing - mid[u, i, 3])
    prior = wrap(mid[u, i, 3] - old[u, i, 3])
    turn = wrap(new[u, i, 3] - mid[u, i, 3])
    speed = np.linalg.norm(mid[u, j, :2] - old[u, j, :2], axis=1)
    gain = abs(err) - abs(wrap(err - turn))
    before = abs(wrap(err + prior)) - abs(err)
    hidden = (features["origin"][:, 17] == 0) & ~clear[u, i, j] & (old[u, i, 14] < 0.1) & (mid[u, i, 14] < 0.1)
    cue = early[:, [1, 3]] > 0
    valid = hidden & (dist < 1500) & (abs(err) > 5) & (abs(err) < 150) & (early[:, 4:6].sum(1) == 0)
    # Compare with another opponent of the same observer at this read.
    # Match on the other event type and exclude the trigger killer as a source.
    table = np.full((len(series), 10, 10), -1)
    table[u, i, j] = np.arange(len(u))
    candidates = table[u, i]
    records = []
    for col, name in enumerate(["gun", "step"]):
        ok = valid & (j != shooter[u]) & (audio[u] if col else True)
        a = np.flatnonzero(ok & cue[:, col])
        b = candidates[a]

        def diff(x, a=a, b=b):
            return abs(x[a, None] - x[b])

        limits = [diff(dist) / 500, diff(abs(err)) / 45, diff(speed) / 16, diff(before) / 10]
        keep = (
            (b >= 0) & ok[b] & ~cue[b, col] & (cue[b, 1 - col] == cue[a, None, 1 - col]) & (np.max(limits, axis=0) <= 1)
        )
        scopes = {"all": keep}
        additional = []
        if later is not None:
            short, blocked = later
            short_gain = abs(err) - abs(wrap(err - wrap(short[u, i, 3] - mid[u, i, 3])))
            additional = [("short5", (short_gain >= 5).astype(float))]
            stable = blocked[u, i, j]
            scopes.update(opposite=keep & (err[a, None] * err[b] < 0), blocked=keep & stable[a, None] & stable[b])
        emitters, targets = a, b
        for scope, keep in scopes.items():
            a, b = emitters, targets
            cost = np.where(keep, np.sum(limits, axis=0), np.inf)
            pair = b[np.arange(len(a)), cost.argmin(1)]
            use = keep.any(1)
            a, b = a[use], pair[use]
            assert (u[a] == u[b]).all() and (i[a] == i[b]).all() and (j[a] != j[b]).all()
            print(
                name,
                "matched, reads, opposite bearing",
                len(a),
                len(np.unique(u[a])),
                (err[a] * err[b] < 0).sum(),
                flush=True,
            )
            for outcome, y in [
                ("turn5", (gain >= 5).astype(float)),
                ("prior5", (before >= 5).astype(float)),
                ("degrees", gain.clip(-45, 45)),
                *additional,
            ]:
                if not len(a):
                    continue
                _, g = np.unique(series[u[a]], return_inverse=True)
                count = np.bincount(g)
                total = np.bincount(g, weights=y[a] - y[b])
                draw = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
                lo, hi = np.quantile(total[draw].sum(1) / count[draw].sum(1), [0.025, 0.975])
                records.append(
                    dict(
                        cue=name,
                        **({"scope": scope} if later is not None else {}),
                        outcome=outcome,
                        pairs=len(a),
                        reads=len(np.unique(u[a])),
                        series=len(count),
                        emitter=y[a].mean(),
                        control=y[b].mean(),
                        low=lo,
                        high=hi,
                    )
                )
    report = pd.DataFrame(records)
    print(report.round(4).to_string(index=False), flush=True)
    filename = "worldkillorient16" if later is None else "worldkilllongturn16"
    report.to_csv(OUT / f"{filename}_turns.csv", index=False, float_format="%.10f")
    bank = {k: features[k] for k in ("refresh", "updated", "frozen", "reaction", "ready", "early", "late", "full")}
    base = features["full"]
    weight = valid * np.exp(-dist / 1000)
    common = np.c_[base, weight, weight * abs(err) / 180, weight * before.clip(-30, 30) / 30, weight * speed / 30]
    change = gain.clip(-30, 30) / 30
    motion = np.c_[common, weight * change]

    def add(source, response):
        return np.c_[motion, (weight * response)[:, None] * source]

    other = encode(i, swap[u, j], 0)[:, [1, 3]] > 0
    bank.update(
        common=common,
        motion=motion,
        orient=add(cue, change),
        wrong=add(other, change),
        prior=add(cue, before.clip(-30, 30) / 30),
        gun=add(cue[:, :1], change),
        step=add(cue[:, 1:], change),
        turn=add(cue, abs(turn).clip(0, 30) / 30),
    )
    tests = [("orient", k) for k in ("full", "common", "motion", "wrong", "prior", "turn", "gun", "step", "late")] + [
        ("motion", "common"),
        ("step", "motion"),
        ("gun", "motion"),
    ]
    from gapfresh16 import rotate

    rotated = rotate(mid[:, :, 5] > 0)[u, j]
    assert (rotated != j).all()
    killer = (j == shooter[u])[:, None]
    bank.update(
        rotated=add(encode(i, rotated, 0)[:, [1, 3]] > 0, change),
        killer=add(cue & killer, change),
        others=add(cue & ~killer, change),
        role=add(killer, change),
    )
    tests.extend(
        [("orient", k) for k in ("rotated", "killer", "others", "role")] + [("killer", "role"), ("role", "motion")]
    )
    if later is not None:
        bank.update(
            short=add(cue, short_gain.clip(-30, 30) / 30),
            blocked=add(cue, change * stable),
            opened=add(cue, change * ~stable),
        )
        tests.extend([("orient", k) for k in ("short", "blocked", "opened")])
    values = [("orient", "direct"), ("orient", "full"), ("motion", "direct")]
    return bank, context, tests, values


if __name__ == "__main__":
    main(
        partial(trigger, landmark=partial(select, extension=wrap, with_middle=True), output="worldkillorient16"),
        edges=True,
    )
