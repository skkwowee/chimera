"""T-win from the +16 survivor landmark, fixed injury roles.
Only reports not exhausting HP with both duelists alive through +16.
All models know the injury, fixed clock and survival filter. Frozen
state starts from -1 with reported victim damage removed from HP.
HP replaces health and the live mask only. Geometry moves position,
view angles, stance, flash and line estimates but freezes resources.
Duel drops every other alignment, keeping all resources and site access.
Wrong relabels alignment and visibility within sides while preserving
the player identities for damage, equipment, HP and site summaries.
"""

import numpy as np
import pandas as pd
from crocoitebuylinear16 import models, rotate
from crocoiteonsetcover16 import at, degrees, g, m, plans, rays
from crocoiteonsetnet16 import development, sample
from crocoitepulserays16 import refresh
from crocoiterolealert16 import timing


def eligible(z):
    a, b = timing(z)
    q = np.arange(len(a))
    return (a > 16) & (b > 16) & (z["dmg"] < at(z, -1)[q, z["j"], 5])


def designs(d, z, only=False):
    slot = np.arange(10)
    side = np.where(slot < 5, 1.0, -1.0)
    i, j = z["i"], z["j"]
    q = np.arange(len(i))
    sign = side[j]
    old = at(z, -1).copy()
    old[q, j, 5] = np.maximum(0.0, old[q, j, 5] - z["dmg"])
    current = at(z, 16)
    live = (current[:, :, 5] > 0) & z["live"]
    # Keep matrix shape for reuse. Empty-side rows never enter a fit.
    empty = ~(live[:, :5].any(1) & live[:, 5:].any(1))
    live[empty] = z["live"][empty]
    now = refresh(z)[:, 1, :, :, 0]

    def resources(a, h, clear=now):
        w = dict(
            z,
            clear=np.broadcast_to(clear[:, None], (len(now), 3, 10, 10)),
            live=h,
            x=np.repeat(a[:, None], 3, 1),
            t=z["t"] + 16,
        )
        return models(d, w)["clock"]

    def sight(a, h, clear, mode="full"):
        mask = h[:, :, None] & h[:, None, :] & (slot[:, None] // 5 != slot // 5)
        view = clear & mask
        aim = view * np.exp(-degrees(a) / 10) * (a[:, :, 14, None] <= 0)
        if mode == "duel":
            duel = (slot == i[:, None]) | (slot == j[:, None])
            pair = duel[:, :, None] & duel[:, None, :]
            view = view & pair
            aim *= pair
        if mode == "wrong":
            peer = rotate(h)
            key = q[:, None, None], peer[:, :, None], peer[:, None, :]
            view = view[key] & mask
            aim = aim[key] * mask
        allies = h & (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
        cover = np.c_[(view[q, :, i] & allies).any(1), (aim[q, :, i] * allies).max(1), aim[q, i, j], aim[q, j, i]]
        weight = h * (0.5 + 0.005 * a[:, :, 5]) * (0.7 + 0.3 * (a[:, :, 6] > 0))
        return np.c_[cover * sign[:, None], aim.max(1) @ side, aim.max(2) @ side, (aim.max(1) * weight) @ side]

    x = resources(current, live)
    angles = sight(current, live, now)
    out = dict(full=np.c_[x, angles])
    if only:
        return out
    before = rays(z)[:, 2, :, :, 0]
    hp = old.copy()
    hp[:, :, 5] = current[:, :, 5]
    geo = current.copy()
    geo[:, :, 5:11] = old[:, :, 5:11]
    stale = old.copy()
    stale[:, :, 5:11] = current[:, :, 5:11]
    prior = sight(old, z["live"], before)
    out.update(
        frozen=np.c_[resources(old, z["live"], before), prior],
        hp=np.c_[resources(hp, live, before), sight(hp, live, before)],
        geometry=np.c_[resources(geo, z["live"]), sight(geo, z["live"], now)],
        resources=x,
        duel=np.c_[x, sight(current, live, now, "duel")],
        wrong=np.c_[x, sight(current, live, now, "wrong")],
        stale=np.c_[x, sight(stale, live, before)],
        history=np.c_[x, angles, prior],
    )
    return out


def updated(d, z):
    """Full-length matrix. Restrict fitting and scoring to eligible(z)."""
    return designs(d, z, only=True)["full"]


def main():
    z = sample()
    d = development()[0]
    h = eligible(z)
    v = designs(d, z)
    y = d.win.to_numpy()[z["r"]].astype(float)
    assert all(np.isfinite(a[h]).all() for a in v.values())
    units = plans(z, h)
    no_death = ((at(z, 16)[:, :, 5] > 0) == z["live"]).all(1)
    units["intact"] = plans(z, h & no_death)["round"]
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        pred = {}
        for k, x in v.items():
            p = np.zeros(len(h))
            for tr, te in zip(*cv, strict=True):
                a, b = tr & h, te & h
                train, st = m.transform(x, a)
                p[b] = m.expit(st(x[b]) @ m.logistic(train, y[a], penalty=120))
            pred[k] = p
        for scope, (idx, reduce) in units.items():
            loss = {k: reduce(((p - y) ** 2)[:, None]) for k, p in pred.items()}
            for k, a in loss.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[idx].reset_index(drop=True),
                        "win",
                        split,
                        scope,
                        k + "_vs_full",
                        ["brier"],
                        a,
                        loss["full"],
                    )
            if scope == "round":
                print(split, len(idx), {k: round(float(a.mean()), 6) for k, a in loss.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitepulsevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
