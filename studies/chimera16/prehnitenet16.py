"""Prehnite. Can the next burst finish a duel before a reply?

Build a soft race between the active guns of each living opposing
pair at the injury tick. Coarse damage and cycle anchors are feature
knots, never game rules, labels or hard kill constraints. Train a
correction to all four early gun kill intervals and propagate its
normalizer into each player's death odds and the joint set law.
Keep Dioptase's wound logits, now conditional on updated survival.

Primary against the original three-seed factor model is squared
error of the predicted two-second HP difference. Evaluate elapsed
time, ownership, movement, health and opponent controls by changing
only the added features. Spectator forecasts, development only.
"""

import numpy as np
from dioptasenet16 import OUT, Health, future, run, save, setup, torch
from dioptasenet16 import design as parent
from monaziteear16 import REV, K, V, indices
from monazitenet16 import features, read

TEST = ("past", "other", "stationary", "equal", "solo", "long", "quiet")
WIDTH = 18


def path(s, k):
    return OUT / f"prehnitenet-{s}-{k}-local.npz"


def state(t):
    raw, names = read(t)
    return setup(t), raw, names


def races(t, u, state, key):
    _, raw, names = state
    age = 16 if key == "past" else 0
    kit, delay = features(t, raw, names, age)
    now = np.nan_to_num(raw[:, 1 - age // 16])
    live = t["live"]
    if key == "other":
        ix = (np.arange(len(live))[:, None], indices(live))
        kit, delay, now = kit[ix], delay[ix], now[ix]
    family = kit[:, K, :8]
    ready = kit[:, K, 8]
    # Broad knots for potential attrition, not exact weapon damage.
    body = family @ np.array([100, 70, 27, 24, 23, 45, 16, 17], "f")
    cycle = family @ np.array([85, 75, 6, 6, 6, 15, 10, 5], "f")
    pos = t["pos"][:, :, 3 if age else 5]
    hp = pos[:, V, 5]
    armor = pos[:, V, 6] > 0
    if key == "equal":
        hp = np.full_like(hp, 100)
        armor = np.ones_like(armor)
    power = body * np.where(armor, 1, 1.25)
    rounds = np.ceil(hp / power.clip(1)).clip(1, 7)
    wait = delay[:, K]
    time = wait + cycle * (rounds - 1)
    ammo = now[:, K, 8]
    ray = u["ray"][:, REV][..., 3]
    start = ray[:, :, 0]
    near = ray[:, :, 1:].mean(2)
    if key == "stationary":
        near = start
    aim = np.maximum(start, near)
    # Expose interactions with the reciprocal line as well as a
    # one-sided estimate. No look ahead for direction or weapon.
    best = np.exp(-time / 16) * ready
    first = np.exp(-wait / 8) * ready
    own = np.stack(
        [
            rounds == 1,
            rounds == 2,
            rounds >= 4,
            ammo < rounds,
            best,
            first,
            best * start,
            best * near,
            first * start,
            (rounds == 1) * aim,
            (rounds == 2) * aim,
            (ammo < rounds) * aim,
        ],
        2,
    )
    opposing = best[:, REV]
    mutual = np.stack(
        [
            opposing,
            opposing * aim,
            opposing * aim[:, REV],
            (best - opposing) * aim * aim[:, REV],
            (first - first[:, REV]) * aim,
            (time < wait[:, REV]) * ready[:, REV] * aim,
        ],
        2,
    )
    if key == "solo":
        mutual *= 0
    valid = live[:, V] & live[:, K]
    x = np.concatenate([own, mutual], 2) * (valid * ready)[:, :, None]
    assert x.shape == (len(live), 50, WIDTH) and np.isfinite(x).all()
    return x.astype("f")


def design(t, u, state, k):
    args, prior, steps = parent(t, u, state[0], k)
    aux = races(t, u, state, k)
    return args, np.c_[prior, aux.reshape(len(aux), -1)], steps


class Race(Health):
    def __init__(self, *args):
        super().__init__(*args)
        self.burst = torch.nn.Parameter(torch.zeros(args[0], WIDTH, 4, device=self.bit.device))

    def forward(self, x, e, z, live, op, offset, adjustment=None):
        n, m = live.shape[:2]
        size = 50 * WIDTH
        (out, cond), event, amount, _ = super().forward(x, e, z, live, op, offset[..., :-size])
        f = offset[..., -size:].reshape(n, m * 50, WIDTH)
        adjusted = cond + (2 * (f @ self.burst)).reshape(n, m, 10, 5, 4)
        if adjustment is not None:
            adjusted = adjusted + adjustment
        bump = adjusted.logsumexp(-1)
        old = out[1]
        ending = torch.cat([old[..., :5] + bump, old[..., 5:]], -1)
        delta = ending.logsumexp(-1) - old.logsumexp(-1)
        energy = out[0] + (delta * live) @ self.bit.T
        dead = energy.softmax(-1) @ self.bit
        return ((energy, ending, *out[2:]), adjusted.log_softmax(-1)), event, amount, dead


def compact(t, v, p):
    q = save(t, v, p)
    # Keep individual early deaths by tick 8 and 24 for a race audit.
    early = p[:, 1475:1675].reshape(len(p), 10, 5, 4)[:, :, :, :2].sum(2)
    ret = {k: a for k, a in q.items() if k not in ("turn", "hit", "reply")}
    reply = q["reply"].astype(float)
    err = ((reply - np.eye(3)[v["lag"]][:, :, :2]) ** 2).sum((1, 2))
    return {**ret, "burst": early, "trade_error": err, "trade_chance": reply.sum((1, 2))}


if __name__ == "__main__":
    run(path, lambda s: ("race",) + (TEST if s == "strict" else ()), state, design, Race, compact, future, 1695)
