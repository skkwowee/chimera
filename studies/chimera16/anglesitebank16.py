"""Anglesite. At the +250 ms clock, which T could recover or plant C4?

Build a shared feature set per T, including both teams' proximity,
movement and orientation around the last reported drop or live holder.
Estimate intercept risk from an opponent's alignment, visibility and
fire readiness. Footstep and gun reports are demo-derived proxies.
The reference point does not model a dropped object's flight. No
future events are consulted here. All ten players are spectator data.
"""

import numpy as np
from anglesiteevent16 import FILE
from orpimentbank16 import read
from orpimentfeatures16 import board, rotate


def load():
    z = read()
    with np.load(FILE) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update({k: f[k] for k in ("item", "release", "future")})
    return z


def design(z, mode):
    live = z["live"]
    n = len(live)
    row = np.arange(n)[:, None]
    slot = np.arange(10)
    attack = slot < 5
    peer = rotate(live)
    x = z["cur"]
    old = z["old"]
    c4, selected, zone = z["item"].transpose(2, 0, 1)
    brief = z["release"]
    if mode == "wrong":
        c4, selected = c4[row, peer], selected[row, peer]
    kit = z["kit"].copy()
    kit[:, :, 0] = c4
    kit[:, :, 12] = selected * 3
    raw = board(dict(z, kit=kit), "static" if mode == "still" else "race")
    alive = np.where(z["valid"][:, :, None], z["remain"], live[:, None])
    if mode == "current":
        alive = np.broadcast_to(live[:, None], alive.shape)
        raw = np.broadcast_to(raw[:, :1], raw.shape)
    p = x[:, :, :3]
    v = (p - old[:, :, :3]) * 4
    if mode == "still":
        v = v * 0
    if mode == "back":
        v = -v
    if mode == "shift":
        v = v[row, peer]
    known = c4.any(1)
    dropped = brief[:, 0] > 0
    if mode == "lost":
        dropped = dropped & False
    ok = known | dropped
    origin = (p * c4[:, :, None]).sum(1) + brief[:, 4:] * dropped[:, None]
    delta = origin[:, None] - p
    distance = np.linalg.norm(delta, axis=2)
    projected = np.linalg.norm(delta - v, axis=2)
    closure = (distance - projected).clip(-250, 250) / 250
    yaw = np.deg2rad(x[:, :, 3])
    facing = np.cos(yaw - np.arctan2(delta[:, :, 1], delta[:, :, 0]))
    kernel = np.exp(-distance / 420) * ok[:, None]
    weight = kernel * live * (~c4)
    risk = weight * (slot >= 5)
    nearby = weight * attack
    alone = nearby.max(1)
    crowd = nearby.sum(1)
    context = np.column_stack(
        [
            known,
            dropped,
            dropped * np.log1p(brief[:, 1] / 64),
            dropped * brief[:, 3],
            alone,
            crowd,
            risk.max(1),
            risk.sum(1),
            (nearby * closure).sum(1),
            (risk * closure).sum(1),
            (nearby * facing).sum(1),
            (risk * facing).sum(1),
            selected.any(1),
            (zone & c4).any(1),
        ]
    )
    dist = z["dist"][:, 1]
    site = dist.min(1)
    now = (z["dist"][:, 2].min(1) - site).clip(-250, 250)
    if mode == "still":
        now = now * 0
    threats = live[:, 5:, None] & live[:, None, :5]
    exposed = z["seen"][:, 5:, :5] & threats
    opportunity = z["seen"][:, :5, 5:].transpose(0, 2, 1) & threats
    watch = np.exp(-z["aim"][:, 5:, :5] / 9)
    ready = (x[:, 5:, 8] > 0) & (x[:, 5:, 9] == 0) & (x[:, 5:, 14] <= 0)
    aim = np.exp(-z["aim"][:, :5, 5:] / 9).transpose(0, 2, 1)
    duel = (watch * exposed * ready[:, :, None] * (1 - aim * opportunity)).max(1)
    heard = z["reports"][:, :5]
    reports = np.concatenate([heard[..., 1].sum(3), heard[..., 2].max(3), heard[..., 4].max(3)], 2)
    response = np.stack(
        [duel, exposed.any(1), opportunity.any(1), z["shots"][:, :5], np.exp(-z["since"][:, :5] / 8)], 2
    )
    cues = np.concatenate([reports, response], 2)
    if mode == "mute":
        cues[:, :, :6] = 0
    if mode == "blind":
        cues *= 0
    if mode == "ear":
        cues[:, :, :6] = cues[row, peer[:, :5], :6]
    base = np.stack(
        [
            c4,
            selected,
            zone,
            slot == z["i"][:, None],
            slot == z["j"][:, None],
            x[:, :, 5] / 100,
            x[:, :, 7] / 5000,
            x[:, :, 14] > 0,
            np.exp(-site / 550),
            np.exp(-site / 150),
            now / 250,
            kernel,
            np.exp(-distance / 120) * ok[:, None],
            weight / (crowd[:, None] + 0.001),
            weight == alone[:, None],
            weight * closure,
            weight * facing,
            closure * ok[:, None],
            facing * ok[:, None],
            np.exp(-projected / 250) * ok[:, None],
            (slot == brief[:, 2:3]) * dropped[:, None],
        ],
        2,
    )
    keep = alive * c4[:, None]
    ally = alive * nearby[:, None]
    rest = alive * risk[:, None]
    global_x = np.concatenate(
        [
            raw,
            np.broadcast_to(context[:, None], (n, 16, context.shape[1])),
            np.stack([keep.sum(2), ally.max(2), ally.sum(2), rest.max(2), rest.sum(2)], 2),
        ],
        2,
    )
    per = np.concatenate([base[:, :5], cues], 2) * live[:, :5, None]
    # No observed losses used in this grid of sixteen hypothetical futures.
    shape = (n, 16, 5)
    g = np.concatenate(
        [
            np.broadcast_to(global_x[:, :, None], (*shape, global_x.shape[-1])),
            np.broadcast_to(per[:, None], (*shape, per.shape[-1])),
            alive[:, :, :5, None],
        ],
        3,
    ).astype("f")
    assert np.isfinite(g).all()
    return g
