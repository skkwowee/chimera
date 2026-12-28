"""Contextual value of the next 5v4 exchange. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldallychoice16 import assign, compare, evaluate, main, study


def audit(rows, calls, t, ix, k, q, team, enemy, full, d, r, use, split, train, fold, model, truth, win, rich):
    x = t["now"][ix]
    opener = x[q, k]
    side = np.where(k < 5, 1.0, -1.0)
    elapsed = t["clock"][ix]
    planted = x[:, :, 13].any(1)
    before = ~planted
    left = np.where(before, np.maximum(115 - elapsed, 0), 0)
    pressure = np.where(before, (60 - left) / 60, 0)

    def totals(x):
        return x[:, :, [5, 6, 7]].sum(1) / np.array([100, 100, 4500])

    diff = totals(np.concatenate([team, opener[:, None]], 1)) - totals(enemy)
    gear = diff[:, 2]
    relative = np.c_[np.ones(len(q)), k < 5, elapsed / 100, opener[:, 5] / 100, opener[:, 7] / 4500, diff]
    phase = np.c_[relative, planted, side * planted, side * pressure]
    context = np.c_[phase, gear * side, gear * pressure, gear**2]
    target = 0.998 * win + 0.001
    truth4 = truth.sum(2)
    probs = rich.sum(2)
    assert (probs.sum(1) <= 1).all()

    def direct(z):
        return expit((z * model(z, target, q)[fold]).sum(1))

    def price(z, features):
        recorded = (truth4[:, :, None] * features).sum(1)
        co = model(np.c_[z, recorded], target, q)[fold]
        raw = (z * co[:, : z.shape[1]]).sum(1)
        values = expit(raw[:, None] + (co[:, None, z.shape[1] :] * features).sum(2))
        return expit(raw) + (probs * (values - expit(raw)[:, None])).sum(1), values

    role = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    trade = role[:, :, 1:2]
    equal = trade + role[:, :, 3:4]

    def cross(flag, cov):
        return flag * cov[:, None, :]

    cov = np.c_[side, pressure, gear]
    bank = {}
    values = {}
    for name, z in dict(relative=relative, phase=phase, context=context).items():
        bank[name] = direct(z)
        bank[name + "Role"], values[name + "Role"] = price(z, role)
    for name, extra in dict(
        tradeSide=cross(trade, cov[:, :1]),
        tradeClock=cross(trade, cov[:, 1:2]),
        tradeGear=cross(trade, cov[:, 2:]),
        tradeAll=cross(trade, cov),
        equalAll=cross(equal, cov),
        equalSide=cross(equal, cov[:, :1]),
        equalClock=cross(equal, cov[:, 1:2]),
        equalGear=cross(equal, cov[:, 2:]),
    ).items():
        bank[name], values[name] = price(context, np.concatenate([role, extra], axis=2))
    for name, extra in dict(
        clockOnly=cross(trade, cov[:, 1:2]),
        sideClock=cross(trade, cov[:, :2]),
        urgency=cross(trade, np.c_[pressure, side * pressure]),
    ).items():
        bank[name], values[name] = price(phase, np.concatenate([role, extra], axis=2))
    tests = (
        [
            ("phase", "relative"),
            ("context", "phase"),
            ("relativeRole", "relative"),
            ("phaseRole", "phase"),
            ("contextRole", "context"),
            ("contextRole", "relativeRole"),
        ]
        + [
            (name, "contextRole")
            for name in values
            if not name.endswith("Role") and name not in ("clockOnly", "sideClock", "urgency")
        ]
        + [("tradeAll", "equalAll"), ("phaseRole", "relativeRole")]
        + [(name, "phaseRole") for name in ["clockOnly", "sideClock", "urgency"]]
    )
    scores = {name: ((p - win) ** 2)[:, None] for name, p in bank.items()}
    for scope, mask in dict(all=use, preplant=use & before).items():
        compare(rows, d, r, mask, 64, scope, split, scores, tests, ["winner"])
    for team_name, flag in [("T", side > 0), ("CT", side < 0)]:
        for group, subset in dict(
            all=before,
            early=before & (left > 60),
            late=before & (left < 20),
            behind=before & (gear < 0),
            planted=planted,
        ).items():
            sel = use & flag & subset
            actual = sel & (truth4[:, 1] > 0)
            alarm = sel & (probs[:, 1] >= 0.25)
            ok = alarm & actual
            calls.append(
                dict(
                    split=split,
                    side=team_name,
                    group=group,
                    reads=sel.sum(),
                    wins=win[sel].sum(),
                    predicted=bank["contextRole"][sel].sum(),
                    trades=actual.sum(),
                    expected=probs[sel, 1].sum(),
                    trade_wins=win[actual].sum(),
                    fixed=values["contextRole"][actual, 1].sum(),
                    varied=values["tradeAll"][actual, 1].sum(),
                    calls=alarm.sum(),
                    correct=ok.sum(),
                    false=(alarm & ~actual).sum(),
                    forecast=probs[alarm, 1].sum(),
                    half=(ok & (t["tags"][ix, 2] >= 96)).sum(),
                )
            )
    print(split, rows[-1], flush=True)


if __name__ == "__main__":
    main(
        partial(
            study, analysis=partial(evaluate, extension=partial(assign, extension=audit)), prefix="worldrolecontext16"
        )
    )
