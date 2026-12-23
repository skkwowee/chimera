"""Spectator C4 possession, team utility and two-site pressure at the landmark."""

import numpy as np
from crocoiteeuclaseagatecover16 import rotate
from crocoiteeuclasegaleitems16 import FILE as ITEMS
from crocoiteeuclasegaleroute16 import FILE as ROUTE
from crocoiteeuclasejaderole16 import ACTION, roles


def fields(b, z):
    s = b["s"]
    live = b["alive"]
    n = len(s)
    idx = np.arange(n)[:, None]
    x = z["x"][s, 4]
    clock = b["state"][:, 0]
    wrong = rotate(live)
    with np.load(ITEMS) as f:
        inv = f["inv"]
    with np.load(ROUTE) as f:
        now = f["now"]
        old = f["old"]
    with np.load(ACTION) as f:
        cue = f["recent"]
        move = f["base"]
    _, risk = roles(b, z)
    carrier = inv[:, 1, :, 0].astype(bool)
    assert (carrier <= live).all()
    has = carrier.any(1)
    drop = (inv[:, 0, :, 0].astype(bool) & ~live).any(1) & ~has
    print("has, lost", has.sum(), drop.sum())
    utility = inv[:, 1, :, 1:6].astype(float)
    weapon = inv[:, 1, :, 6:10].astype(float)

    def diff(v):
        return v[:, :5].sum(1) - v[:, 5:].sum(1)

    stock = np.c_[diff(utility), diff(weapon)]
    equipment = np.c_[diff(utility.sum(2)), diff(weapon.sum(2))]
    delta = x[:, :, None, :3] - x[:, None, :, :3]
    prox = np.exp(-np.linalg.norm(delta, axis=-1) / 850) * live[:, None, :] * (1 - np.eye(10))

    def objective(a, prev, who):
        # Select a soft site focus from the carrier's current route only.
        def take(y):
            return np.einsum("ij,ij...->i...", who, y)

        access = take(a)
        peak = access.max(1)
        weight = access**3
        weight /= weight.sum(1, keepdims=True).clip(1e-12)
        local = (a * weight[:, None]).sum(2)
        approach = ((a - prev) * weight[:, None]).sum(2).clip(-0.15, 0.15) * 5
        near = take(prox)
        flag = np.c_[has, drop, has * clock]
        route = np.c_[flag, peak, peak * clock, access.min(1)]
        team = np.c_[
            route,
            local[:, :5].sum(1) - peak,
            local[:, 5:].sum(1),
            local[:, 5:].max(1),
            near[:, :5].max(1),
            near[:, 5:].max(1),
        ]
        recent = np.c_[team, take(approach), diff(approach), take(move[:, :, :2]), take(cue), take(risk)]
        return flag, route, team, recent

    a = now[:, :, :, 0]
    flag, route, team, recent = objective(a, old[:, :, :, 0], carrier)
    line = objective(now[:, :, :, 1], old[:, :, :, 1], carrier)[2]
    swap = objective(a, old[:, :, :, 0], carrier[idx, wrong])[2]
    t, c = a[:, :5].sum(1), a[:, 5:].sum(1)
    focus = np.c_[(t - c).max(1), (t * c).sum(1), np.abs(t[:, 0] - t[:, 1]), np.abs(c[:, 0] - c[:, 1])]
    return dict(
        bare=flag[:, :0],
        flag=flag,
        route=route,
        team=team,
        recent=recent,
        line=line,
        swap=swap,
        focus=focus,
        stock=stock,
        equipment=equipment,
        combined=np.c_[team, equipment],
        all=np.c_[recent, stock, focus],
    )
