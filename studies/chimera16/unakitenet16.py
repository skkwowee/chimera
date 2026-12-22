"""Unakite. Which updates at the equalizer help predict the next pair?

Reuse the same Ruby motion network and all active training clocks.
After a single kill that put one side ahead by one, take its first net
margin change within 320 ticks if it is a unique equalizing gun kill.
Use only past and present deaths to find the preceding read. Keep
current roster, clock, bomb and killer flags in every refit. On other
rows all conditions use the current snapshot. Primary development
comparison is strict 51-way pair Brier, fresh versus prior on these ties.

Lane updates restore directed geometry, routes and projected rays.
Body restores poses, equipment and history. Events restores actions,
damage and estimated sound. Role updates select these by player and
outgoing edge origin, before recomputing the encoder inputs. Edges
also describe their targets. Mixing snapshots is feature attribution,
not a coherent simulation of a world or a player's information.
"""

import numpy as np
from dahliabank16 import V
from gapfresh16 import rotate
from rubybank16 import BANK
from rubymove16 import inputs as build
from rubynet16 import OUT, Race, run

MAIN = ("fresh", "prior", "laneonly")
TEST = ("hero", "allies", "rivals", "body", "events", "nosignal", "wrongsignal", "nohero")


def path(s, key):
    return OUT / f"unakitenet-{s}-{key}-local.npz"


def previous(z):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    count = z["live"].reshape(-1, 2, 5).sum(2)
    n = len(count)
    idx = np.arange(n)
    before = idx.copy()
    side = z["i"] // 5
    lead = count[idx, side] - count[idx, 1 - side]
    history = {}
    lo, hi = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    for j in np.lexsort((z["tick"], z["r"])):
        if not z["active"][j]:
            continue
        r, t = z["r"][j], z["tick"][j]
        rows = e[lo[j] : hi[j]]
        ticks = rows[:, 1]
        if (ticks == t).sum() != 1:
            continue
        if lead[j] == 1:
            history[r] = j
        elif lead[j] == 0 and r in history:
            k = history[r]
            u = z["tick"][k]
            if side[j] == side[k] or not 0 < t - u <= 320:
                continue
            middle = rows[(ticks > u) & (ticks < t)]
            if len(middle):
                changes = np.bincount(middle[:, 1] - u, weights=np.where(middle[:, 3] < 5, 1, -1))
                if changes.any():
                    continue
            assert (z["live"][k] | ~z["live"][j]).all()
            before[j] = k
    print("preceding lead", (before != idx).sum(), flush=True)
    return before


def inputs(z, key):
    if "earlier" not in z:
        z["earlier"] = previous(z)
        with np.load(BANK) as f:
            np.testing.assert_array_equal(z["kills"], f["kills"])
            z["rays"] = f["edges"]
    if key == "fresh":
        return build(z, "motion")
    old = z["earlier"]
    same = np.arange(10) // 5 == z["i"][:, None] // 5
    hero = np.arange(10) == z["i"][:, None]
    role = {"hero": hero, "allies": same & ~hero, "rivals": ~same, "nohero": ~hero}.get(key)
    out = z.copy()
    groups = {
        "laneonly": ["geom", "routes", "rays"],
        "body": ["x", "weapon", "helmet", "past"],
        "events": ["packets", "packet", "damage"],
    }
    for name, keys in groups.items():
        for k in keys:
            if key == name or (key in ("nosignal", "wrongsignal") and k != "packet"):
                continue
            x = z[k]
            if key == "wrongsignal":
                peer = rotate(z["live"])
                out[k] = np.where(
                    (old != np.arange(len(old)))[:, None, None, None, None], x[np.arange(len(x))[:, None], peer], x
                )
                continue
            if role is None:
                out[k] = x[old]
                continue
            if k in ("packet", "packets"):
                mask = role
            elif k in ("routes", "rays", "damage"):
                mask = role[:, V]
            else:
                mask = role[:, None, :]
            out[k] = np.where(mask.reshape(mask.shape + (1,) * (x.ndim - mask.ndim)), x, x[old])
    return build(out, "motion")


if __name__ == "__main__":
    run(MAIN, TEST, path, Race, build=inputs)
