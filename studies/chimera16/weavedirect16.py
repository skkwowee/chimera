"""Win-only audit of ripplejoint on identical impact information.

All designs fit only the victim-side round outcome. Universe is precisely
the union of columns fed to the two tactical forecasters and win surface
at impact. No realized casualty ever enters these fits. Strict folds hold
out both teams, event and map. Multiple incidents in one round can repeat
the same label. Intervals resample clusters with fitted forecasts fixed.
"""

import numpy as np
import pandas as pd
from exactbridge16 import partners
from history16 import OUT, development
from rippleaway16 import CACHE, design, prepare
from ripplegrid16 import read
from ripplejoint16 import extra, fetch
from ripplepath16 import designs, pred


def inputs(d, t):
    assert CACHE.exists()
    z = prepare(d)
    for key in ["r", "tick", "i", "j"]:
        np.testing.assert_array_equal(z[key], t[key])
    basic = designs(t)
    kit, site = extra(t)
    forms, _ = design(z)
    local = forms["local"]
    away = forms["full"]
    n = local.shape[1]
    direct = np.c_[basic["direct"], 0.25 * kit, site, 0.25 * local[:, -6:], 0.25 * away[:, n:]]
    # Retain every unique signal used by either projection, even
    # indicators or transformations duplicated by a previous column.
    expanded = np.c_[direct, 0.25 * local[:, :-6]]
    detail = np.c_[basic["raw"][:, basic["state"].shape[1] :], kit, away]
    raw = np.c_[basic["state"], site, detail]
    np.testing.assert_array_equal(t["count"], basic["state"][:, :2])
    return dict(
        direct=direct,
        expanded=expanded,
        raw=raw,
        state=basic["state"],
        detail=detail,
        site=site,
        kit=kit,
        away=away,
        local=local,
    )


def interactions(v, t):
    # Column order is injured side then opposing side. The victim aims
    # at the shooter, and teammate inbound angles face the same opponent.
    s = v["state"]
    w = v["away"]
    k = v["kit"]
    n = s[:, :2]
    hp = s[:, 4:6]
    armor = s[:, 8:10]
    gear = s[:, 6:8]
    focus = s[:, 18:20]
    a = t["action"]
    np.testing.assert_allclose(focus, w[:, [26, 18]])
    np.testing.assert_allclose(w[:, 3:5], n)
    np.testing.assert_allclose(w[:, 5:7], hp)
    line = a[:, [17, 6]]
    head = a[:, [18, 7]]
    broad = a[:, [19, 8]]
    ready = k[:, [20, 29]]
    recent_flash = t["utility"][:, [4, 3]]
    now = k[:, [22, 31]]
    actor_gear = s[:, 20:22]
    active = (0.25 + 0.75 * ready) * (1 - 0.85 * recent_flash)
    aim = active * line * (0.15 + 0.35 * broad + 0.5 * head)
    # Soft opportunity, not the probability of an event. Emphasize a
    # player who can finish an injured opponent already under pressure.
    backup = w[:, 34:36]
    cover = 1 - (1 - aim) * (1 - backup)
    finish = cover * (1.35 - 0.65 * focus[:, ::-1])
    overload = finish * (1 - 0.75 * cover[:, ::-1])
    open_angle = w[:, 65:67]
    exposed = w[:, 67:69]
    weak = w[:, 69:71]
    remote = w[:, 71:73]
    other = (n.min(1) > 1)[:, None]
    # Worst incoming threat is ordered by threatened side, unlike aim.
    risk = (0.2 * open_angle + 0.5 * exposed + 0.3 * weak) * other

    def diff(x):
        return x[:, 0] - x[:, 1]

    def share(x):
        return diff(x) / x.sum(1).clip(min=0.5)

    # Explicit count and resource interactions. Clock orientation is
    # by injured side, as in the original state design.
    sign = 2 * s[:, 13] - 1
    urgency = s[:, 15]
    inventory = np.c_[
        share(hp),
        share(gear),
        share(armor),
        diff(hp / n),
        diff(gear / n),
        diff(armor / n),
        diff(k[:, :2] / n),
        diff(w[:, 11:13] / n),
        diff((hp - focus) / n),
        diff((gear - actor_gear) / n),
        diff((hp + 0.8 * gear) / np.sqrt(n)),
        diff(np.log1p(gear)),
        diff(n) * share(n) ** 2,
        sign * urgency * share(n),
        sign * share(n) ** 2,
        urgency * share(gear),
        urgency * share(hp),
    ]
    duel = np.c_[
        diff(active),
        diff(aim),
        diff(backup),
        diff(cover),
        diff(finish),
        diff(overload),
        diff(aim * (1 - backup)),
        diff(aim * actor_gear),
        diff(cover * focus),
        diff(active * focus),
        diff(line * head),
        diff(line * ready),
        diff(finish * now[:, ::-1]),
        diff(cover[:, ::-1] * now),
    ]
    outside = np.c_[
        diff(risk),
        diff(weak),
        diff(remote),
        diff(w[:, 59:61]),
        diff(exposed),
        diff(open_angle),
        diff(risk * hp / n),
        diff(exposed * (1 - remote)),
        diff(w[:, 52:54]),
        diff(w[:, 54:56]),
        diff(w[:, 56:58]),
    ]
    # Leverage of a possible loss increases as the remaining roster shrinks.
    leverage = np.c_[
        diff(finish / n[:, ::-1]),
        diff(overload / n[:, ::-1]),
        diff(risk / n),
        diff(aim / n[:, ::-1]),
        diff(aim / n),
        diff(focus / n),
        diff(ready / n),
        diff(backup / n),
        diff((n == 1) * finish[:, ::-1]),
        diff((n == 1) * active),
        diff((n == 1) * cover),
        diff(cover * (1 - risk)),
        diff(risk * finish[:, ::-1]),
        diff(risk * finish),
    ]
    return dict(inventory=inventory, duel=duel, outside=outside, leverage=leverage)


def forms(v, t):
    f = interactions(v, t)
    strength = v["state"]
    raw = v["detail"]
    site = v["site"]
    inv = f["inventory"]
    tactical = np.column_stack([f[k] for k in ("duel", "outside", "leverage")])
    # Share coefficients across sides for the tactical contrasts. The
    # original unconstrained inputs remain available with shrinkage.
    fixed = np.c_[strength, site]
    return dict(
        structure=np.c_[fixed, 0.12 * raw, 0.5 * inv, tactical],
        sparse=np.c_[fixed, 0.06 * raw, 0.35 * inv, 0.5 * tactical],
        wide=np.c_[fixed, 0.25 * raw, 0.6 * inv, tactical],
        resource=np.c_[fixed, 0.12 * raw, 0.5 * inv],
        leverage=np.c_[fixed, 0.12 * raw, 0.5 * inv, f["leverage"]],
        tactical=np.c_[fixed, 0.12 * raw, tactical],
    )


def train(d, t, v):
    from concurrent.futures import ThreadPoolExecutor

    y = t["win"]
    tab = fetch("strict", t)
    assert tab["use"].all()
    groups = list(partners(d, t["r"], 0, "both", True))
    seen = np.zeros(len(y), bool)
    for _a, b in groups:
        assert not seen[b].any()
        seen[b] = True
    assert seen.all()
    options = dict(
        direct=(v["direct"], 0.08),
        union=(v["expanded"], 0.08),
        strong=(v["expanded"], 0.016),
        weak=(v["expanded"], 0.4),
        raw=(v["raw"], 0.01),
        standard=(v["raw"], 0.0015),
        shrink=(np.c_[v["state"], v["site"], 0.08 * v["detail"]], 0.08),
    )
    options.update({k: (x, 0.08) for k, x in forms(v, t).items()})

    def fit(name):
        x, c = options[name]
        p = np.empty(len(y))
        for a, b in groups:
            u = x / x[a].std(0).clip(min=0.12) if name == "standard" else x
            p[b] = pred(u, y, a, b, c)
        print(name, np.mean((p - y) ** 2), flush=True)
        return p

    with ThreadPoolExecutor(max_workers=2) as pool:
        bank = dict(zip(options, pool.map(fit, options)))
    np.testing.assert_allclose(bank["direct"], tab["direct"], atol=1e-6)
    bank["both"] = tab["both"]
    bank["contrast_mean"] = np.mean([bank[k] for k in ("structure", "sparse", "wide", "leverage", "tactical")], axis=0)
    bank["blend"] = (bank["both"] + bank["contrast_mean"]) / 2
    return bank


def score(d, t, bank):
    from commitstrict16 import compare

    rows = []
    r = t["r"]
    order = np.lexsort((t["j"], t["tick"], r))
    first = order[np.unique(r[order], return_index=True)[1]]
    for sample, idx in [("all", np.arange(len(r))), ("first", first), ("round", np.arange(len(r)))]:
        weights = np.ones(len(idx))
        if sample == "round":
            weights /= np.bincount(r)[r]
        weights /= weights.sum()
        frame = d.iloc[r[idx]]
        y = t["win"][idx]
        for ref in ("direct", "both"):
            q = bank[ref][idx]
            for name, est in bank.items():
                if name == ref:
                    continue
                p = est[idx]
                gain = (q - y) ** 2 - (p - y) ** 2
                rows.append(
                    dict(
                        sample=sample,
                        ref=ref,
                        model=name,
                        n=len(y),
                        brier=weights @ ((p - y) ** 2),
                        gain=weights @ gain,
                        log_gain=weights @ (y * np.log(p / q) + (1 - y) * np.log((1 - p) / (1 - q))),
                        bias=weights @ (p - y),
                        **compare(frame, gain, weights),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = development()[0]
    t = read()
    v = inputs(d, t)
    bank = train(d, t, v)
    np.savez(OUT / "weavedirect-local.npz", r=t["r"], tick=t["tick"], **bank)
    score(d, t, bank).to_csv(OUT / "weavedirect.csv", index=False, float_format="%.10g")
