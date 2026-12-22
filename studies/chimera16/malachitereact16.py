"""Malachite. Direction, center acquisition and return fire at a wound.

Development helpers with no estimated current screen, recent shot
or HP loss. Friendly inputs stop at impact. At +8 through +64 derive
POTENTIAL views of the original shooter, including wall, smoke,
flash and angle estimates. Use the opponent only to label outcomes.
All opportunities remain in every risk set despite deaths, round
ends and earlier replies. No observation is interpreted as perception.
"""

import numpy as np
import pandas as pd
from citrinebank16 import folds
from competition16 import degrees
from history16 import development
from labradoritecue16 import OUT, base, bearing, condition, context, unsigned
from labradoritecue16 import load as source
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

BANK = OUT / "malachitereact-local.npz"


def load():
    with np.load(BANK) as f:
        return dict(f)


def future(t, c):
    b = read()
    idx = pd.MultiIndex.from_arrays([b[k] for k in ("r", "tick", "i", "j")]).get_indexer(
        pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "k", "v")])
    )
    assert idx.min() >= 0
    times = np.arange(8, 65, 8)
    offsets = np.searchsorted(b["off"], times)
    np.testing.assert_array_equal(b["off"][offsets], times)
    x = b["x"][idx[:, None], offsets].reshape(-1, 10, 15)
    d = development()[0]
    clock = (t["tick"][:, None] + times - b["start"][idx, None]).ravel() / 64
    valid = (times <= b["remaining"][idx, None]).ravel()
    wall = np.zeros((len(x), 10, 10), bool)
    smoke = np.zeros_like(wall)
    wall[valid], smoke[valid] = rays(
        d.iloc[t["r"].repeat(len(times))[valid]].reset_index(drop=True), x[valid], clock[valid]
    )
    alive = x[:, :, 5] > 0
    gate = wall & ~smoke & (x[:, :, 14, None] <= 0) & frame(x, x[:, :, 10] > 0)[1] & alive[:, :, None] & alive[:, None]
    g = c["g"]
    u = g[:, None] * len(times) + np.arange(len(times))
    j = c["j"][:, None]
    k = t["k"][g, None]
    view = gate[u, j, k] & (times < c["lost"][:, None])
    tight = degrees(x)[u, j, k] <= 7

    def first(mask):
        return np.where(mask, times, 999).min(1)

    return dict(
        view=first(view),
        center=first(view & tight),
        late=first(view & tight & (times > 32)),
        blocked=first(wall[u, j, k] & smoke[u, j, k] & tight),
    )


def inputs(t, c):
    motion, screen, h = base(t, c)
    context(c)
    r = c["audio"]
    gun, step = r[:, 1, 0], r[:, 0, 0]
    history = []
    for j in (0, 1):
        for v in (r[:, j, 1], r[:, j, 2:].any(1)):
            history.extend([unsigned(v), bearing(v, h)])
    sound = gun.any(1)
    mag = np.c_[unsigned(gun), h["near"] * sound, h["near"] * h["front"] * sound]
    flip = np.random.default_rng(16).integers(2, size=len(gun)).astype(bool)
    noise = np.where(flip[:, None], gun[:, (-np.arange(12)) % 12], gun)
    return dict(
        motion=motion,
        screen=screen,
        history=np.column_stack(history),
        steps=np.c_[unsigned(step), bearing(step, h)],
        mag=mag,
        direction=condition(gun, h),
        flip=condition(noise, h),
        old=condition(r[:, 1, 1], h),
        wrong=condition(gun[t["wrong"]] & sound[:, None], h),
        simple=bearing(gun, h),
    )


def main():
    t, c = source()
    x = inputs(t, c)
    z = {k: v.astype("f") for k, v in x.items()}
    z.update(future(t, c))
    g = c["g"]
    for k in ("r", "tick", "v", "side", "win"):
        z[k] = t[k][g]
    for k in ("j", "turn", "lead", "shot", "hit", "killed", "lost", "victim_fell", "sign", "still", "front"):
        z[k] = c[k]
    z.update({k: c["mask"][k] for k in ("initial", "cold", "new", "alone", "heard")})
    z["flank"] = c["mask"]["side"]
    z.update({k: c["y"][k] for k in ("trade", "clean")})
    z = {k: a[c["ok"]] for k, a in z.items()}
    z.update(folds(development()[0], z["r"]))
    print("labels", len(z["r"]), {k: int((z[k] < 999).sum()) for k in ("view", "center", "late", "hit", "killed")})
    assert np.all(z["center"] >= z["view"]) and np.all(z["late"] >= z["center"])
    if BANK.exists():
        old = load()
        assert set(old) == set(z)
        for k, v in z.items():
            np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(BANK, **z)


if __name__ == "__main__":
    main()
