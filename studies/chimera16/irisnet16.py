"""Iris. Two shooting angles on one opponent at an active kill.

Measure who else could engage each opponent through every directed
edge in Heather. Retain anonymous sound estimates, the existing 3D
and route probes, and action history. Present observations include
both teams, making this a spectator model. A screen is only estimated
and a potential lane is neither perception nor actual coordination.

Primary strict development comparison. Does a partner engaging the
same opponent improve the joint two-second casualty forecast over
focal readiness and direct sight alone? Lane, Partner and Cross fit
the same network. Cross weights support by lateral separation of the
two bearings at the target. Back compares the latest snapshot to
lagged support. Wrong moves partner evidence to another opponent.
Mirror rotates action status among living teammates. Fixed forecasts
and labels share the active Heather kill clocks.
"""

import numpy as np
import torch
from dahliabank16 import REV, K, V
from gapfresh16 import rotate
from heathernet16 import OUT, Losses, inputs, run, tensor

MAIN = ("cross", "lane", "partner")
TEST = ("plain", "back", "wrong", "mirror", "quiet", "peer", "teamcue", "delayed", "still", "swap")


def path(s, key):
    return OUT / f"irisnet-{s}-{key}-local.npz"


def context(z, key):
    live = z["live"]
    n = len(live)
    row = np.arange(n)[:, None]
    alt = rotate(live)
    tick = 0 if key == "back" else 1
    x = z["x"]
    prev, now = x[:, 0], x[:, 1]
    at = x[:, tick]
    arms = z["weapon"] != ""
    ready = arms & (x[..., 8] > 0) & (x[..., 9] == 0) & (x[..., 14] <= 0)
    reports = z["packets"]
    pace = np.linalg.norm(now[:, :, :2] - prev[:, :, :2], axis=-1) * 4
    active = reports[:, :, :, 0].any(2)
    hurt = reports[:, :, :, 3].any(2)
    shift = arms[:, 1] & (z["weapon"][:, 0] != z["weapon"][:, 1])
    opening = z["geom"][:, 1, V, K]
    prior = z["geom"][:, 0, V, K]
    view = opening[:, :, 3]
    align = view * opening[:, :, 5]
    new = view * (1 - prior[:, :, 3])
    good = ready[:, 1, V]
    stop = (pace[:, V] < 70) & (prev[:, V, 5] > 0)
    rushed = active[:, V] & ~stop
    direct = np.stack(
        [
            view * good,
            align * good,
            new,
            new * good,
            new * (1 - view[:, REV]),
            good & stop,
            rushed,
            shift[:, V],
            view * stop,
            align * stop,
            view * active[:, V],
            view * hurt[:, V],
            view * (1 - ready[:, 1, K]),
            view * (1 - view[:, REV]),
        ],
        -1,
    )
    if key == "plain":
        direct.fill(0)

    # Focal lane i to j with supporting shooter k, same team as i.
    slots = np.arange(10)
    eligible = (V[:, None] // 5 == slots // 5) & (V[:, None] != slots) & live[:, None, :]
    eligible &= at[:, None, :, 5] > 0
    eligible &= (at[:, V, 5] > 0)[:, :, None] & (at[:, K, 5] > 0)[:, :, None]
    geom = z["geom"][:, tick]
    to_enemy = geom.transpose(0, 2, 1, 3)[:, K]
    via = to_enemy[:, :, :, 3] * eligible
    back = geom[..., 3][:, K, :] * eligible
    teammate = geom[..., 3][:, V, :] * eligible
    action = active
    seen = ready[:, tick]
    received = hurt
    if key == "mirror":
        action = action[row, alt]
        seen = seen[row, alt]
        received = received[row, alt]
    if key == "back":
        # No current firing or movement status in lagged support.
        action = np.zeros_like(active)
        received = np.zeros_like(hurt)
    origin = at[:, K, :3]
    direction = at[:, V, :3] - origin
    side = at[:, None, :, :3] - origin[:, :, None, :]

    def unit(vec):
        return vec / np.linalg.norm(vec, axis=-1, keepdims=True).clip(1)

    cosine = (unit(direction)[:, :, None, :] * unit(side)).sum(3).clip(-1, 1)
    separation = np.sqrt((1 - cosine) / 2)
    effect = via * seen[:, None, :]
    tight = effect * to_enemy[:, :, :, 4]
    attempt = effect * action[:, None, :]
    lead = geom[:, V, K, 3, None]
    reaction = geom[:, K, V, 3, None]
    own = ready[:, tick, V, None]
    options = z["routes"][:, :, :, 7].max(2).reshape(n, 10, 5)
    partner = options.transpose(0, 2, 1)[:, K % 5] * eligible
    if key in ("still", "back"):
        partner.fill(0)
    route = options[:, V, K % 5, None]
    if key in ("still", "back"):
        route = np.zeros_like(route)
    both = lead * own * effect
    covered = reaction * effect

    def pick(*blocks):
        return np.stack([b.max(2) for b in blocks], 2)

    common = pick(
        via,
        back,
        teammate * via,
        effect,
        tight,
        attempt,
        both,
        covered,
        covered * (1 - back),
        effect * (1 - back),
        back * received[:, None, :],
        partner,
        route * partner,
        partner * own * seen[:, None, :],
        partner * action[:, None, :],
    )
    angles = pick(
        effect * separation,
        both * separation,
        attempt * separation,
        covered * separation,
        tight * separation,
        partner * separation,
        route * partner * separation,
        back * separation,
    )
    if key in ("plain", "lane", "partner"):
        angles.fill(0)
    if key in ("plain", "lane"):
        common.fill(0)
    bundle = np.concatenate([common, angles], 2)
    if key == "wrong":
        bundle = bundle[row, 5 * V + alt[:, K] % 5]
    features = np.concatenate([direct, bundle], 2)
    return np.concatenate([features, features[:, REV]], 2).astype("f")


def make(z, key):
    a, e, *rest = inputs(z, key)
    plus = context(z, key)
    assert np.isfinite(plus).all()
    return a, torch.cat([e, tensor(plus)], -1), *rest


if __name__ == "__main__":
    run(MAIN, TEST, Losses, path, make)
