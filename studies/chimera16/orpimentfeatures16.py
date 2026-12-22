"""Orpiment. Read the map before projecting a near objective.

All features are spectator-only. Compare both bombsites after a
fixed short projection. Hypothetical survivor fractions account for
the expected presence of each injured player and teammate. No actual
future state enters these features. The training loop selects the
realized scenario in training, and enumerates and integrates all
valid possibilities in held matches. Current-only uses none of the
casualty information. Controls reassign velocities, strength, carrier,
cue estimates or the two CT site labels within a clock.
"""

import numpy as np
from gapfresh16 import rotate


def board(z, k):
    x = z["cur"]
    live = z["live"]
    n = len(x)
    row = np.arange(n)[:, None]
    peer = rotate(live)
    roles = np.arange(10)
    kit = z["kit"]
    remain = z["remain"].copy()
    remain[~z["valid"]] = np.broadcast_to(live[:, None], remain.shape)[~z["valid"]]
    if k == "current":
        remain = remain[:, :1] + np.zeros_like(remain)
    held = kit[:, :, 0] > 0
    select = kit[:, :, 12] == 3
    hp = x[:, :, 5] / 100
    supply = x[:, :, 7] / 4800
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    gun = kit[:, :, 6:10].sum(2) > 0
    strength = z["support"]
    if k == "wrong":
        held = held[row, peer]
        select = select[row, peer]
        strength = strength[row, peer]
    if k == "noc4":
        held = held & False
        select = select & False
    dist = z["dist"]
    shift = dist[:, {"static": 1, "back": 3, "shift": 4}.get(k, 2)]
    now = dist[:, 1].copy()
    path = 0.5 * (now + shift)
    if k == "mirror":
        path[:, :, 5:] = path[:, ::-1, 5:].copy()
        now[:, :, 5:] = now[:, ::-1, 5:].copy()
    moving = (now - path).clip(-120, 120) / 120
    arrival = np.exp(-path / 750)
    close = np.exp(-now / 350)
    groups = (roles < 5, roles >= 5)
    sec = (115 - z["time"])[:, None]
    urgency = np.exp(-sec / 20)
    phase = [sec, urgency, sec < 20, sec < 8, sec < 4]

    def total(item, mask):
        return (remain * (item * mask)[:, None]).sum(2)

    unit = np.ones_like(hp)
    t, ct = [total(unit, m) for m in groups]
    pop = t + ct
    slim = pop.clip(1)
    phase.extend([t, ct, pop, t - ct, (t - ct) / slim, t < 0.5, ct < 0.5, t == 1, ct == 1, (t - ct) * urgency])
    for item in [hp, supply, strength, gun, ready, hp < 0.3, kit[:, :, 1], kit[:, :, 2]]:
        a, b = [total(item, m) for m in groups]
        phase.extend([a - b, (a - b) / slim])
    phase.append(total(kit[:, :, 10], groups[1]))
    base = np.stack(np.broadcast_arrays(*phase), 2)
    carrier = remain * held[:, None]
    known = carrier.sum(2)
    c = carrier @ arrival.transpose(0, 2, 1)
    reach = carrier @ close.transpose(0, 2, 1)
    drift = carrier @ moving.transpose(0, 2, 1)
    site = []
    for m in groups:
        force = remain * (strength * m)[:, None]
        site.append(force @ arrival.transpose(0, 2, 1))
    attack, defense = site
    choose = attack + 2 * c
    p = 1 / (1 + np.exp(-2 * (choose[:, :, 0] - choose[:, :, 1])))

    def mean(v):
        return p * v[:, :, 0] + (1 - p) * v[:, :, 1]

    rush = mean(attack)
    hold = mean(defense)
    space = rush - hold
    time_needed = 3.2 + path.min(1) / 220
    late = (carrier * (time_needed > sec)[:, None]).sum(2)
    local = [
        known,
        total(select, groups[0]),
        c.max(2),
        mean(c),
        reach.max(2),
        mean(drift),
        late,
        rush,
        hold,
        space,
        mean(c * (attack - defense)),
        mean(c * attack),
        mean(c * defense),
        mean(attack * defense),
        np.abs(choose[:, :, 0] - choose[:, :, 1]),
        (attack - defense).max(2),
        space * urgency,
        c.max(2) * urgency,
    ]
    for m in groups:
        active = remain * m
        near = active @ close.transpose(0, 2, 1)
        push = active @ (arrival * moving).transpose(0, 2, 1)
        local.extend([mean(near), near.max(2), mean(push)])
    if k == "blank":
        local = [a * 0 for a in local]
    return np.concatenate([base, np.stack(local, 2)], 2).astype("f")


def activity(z, k):
    x = z["cur"]
    live = z["live"]
    slot = np.arange(10)
    enemy = (slot // 5)[:, None] != slot // 5
    possible = live[:, :, None] & live[:, None] & enemy
    aligned = np.exp(-z["aim"] / 9) * possible
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    recent = np.exp(-z["since"] / 8)
    seen = z["seen"] & possible
    lock = aligned * seen * ready[:, :, None]
    risk = lock.max(1)
    exposed = aligned.max(1)
    danger = (aligned * (1 - aligned.transpose(0, 2, 1))).max(1)
    sound = z["reports"]
    take = sound[..., 1].sum(3)
    attend = sound[..., 2].max(3)
    turn = sound[..., 4].max(3)
    cues = np.stack(
        [
            recent,
            risk,
            exposed,
            danger,
            lock.max(2),
            seen.any(2),
            z["shots"],
            take[..., 0],
            attend[..., 0],
            turn[..., 0],
            take[..., 1],
            attend[..., 1],
            turn[..., 1],
        ],
        -1,
    )
    if k == "mute":
        cues[..., 7:] = 0
    if k == "wrong_ear":
        cues[..., 7:] = cues[np.arange(len(x))[:, None], rotate(live), 7:]
    # Preserve listener assignment in contrasts with identical team totals.
    close = np.exp(-z["dist"][:, 1].min(1) / 750)
    tagged = cues[..., 7:] * close[:, :, None]
    cues = np.concatenate([cues, tagged, cues[..., 7:] * exposed[..., None]], 2)
    out = []
    for m in [slot < 5, slot >= 5]:
        a = (live & m)[:, :, None] * cues
        out.extend([a.max(1), a.sum(1)])
    return np.concatenate(out, 1)


def design(z, k):
    g = board(z, k)
    if k in ("audio", "mute", "wrong_ear"):
        a = activity(z, k)
        g = np.concatenate([g, np.broadcast_to(a[:, None], (*g.shape[:2], a.shape[1]))], -1).astype("f")
    assert np.isfinite(g).all()
    return g
