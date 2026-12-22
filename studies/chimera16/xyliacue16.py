"""Xylia. Can the wounded player's allies win the next exchange?

Development only. All 13,875 Salal fresh-impact clocks. Forecast at the
end of the injury tick. Consider only opposing firearm kills at ticks
+1..192. Rescue if a live teammate of the victim kills the shooter before
any such teammate dies. Loss if a live teammate dies to the shooter or
another enemy first. Ignore the original victim's death, even on impact.
Neither includes no such event and tied opposing results. Keep short
rounds, original victims surviving, later plants and overlapping clocks.
This is a local race. The score need not match the net change in players.

Primary fixed before scoring. Compare strict three-state summed Brier,
Joint versus Marginal. Positive gain favors Joint. Both use team counts,
resources, timing, recent firearm events, current aim, lines, readiness,
distance and the same Ulmus reachable opportunities to challenge the
shooter or to reach a teammate. Both separately observe the strongest
pressures, extent of support and alternate attackers. Joint adds shared
opportunity, aim, angular separation around the shooter, and how exposed
the particular players who can challenge are to that shooter's teammates.
The replay can supply geometry, not perceived risk, intent or causation.

Use ridge logistic heads for occurrence and conditional rescue. Additional
time heads split each role into early (+1..63) and delayed (+64..192).
For Late an earlier result counts as null. Price three possible roles
with a second round-winner model fitted on realized training roles only,
integrating predicted probabilities from each held clock. Direct uses
Ulmus state. Rich adds resource-strength interactions. Matched also sees
side-signed tactical inputs. Swap reverses rescue and loss probabilities.
No realized outcome enters a held forecast. All other endpoints are
exploratory. Series intervals keep predictions fixed. Strict excludes
event, teams and map. Refits overlap.

Use the first qualifying alert per round. Break tied clocks by probability
and slot, and report median lead among correct calls only. Equal-volume
thresholds use retrospective round peaks. Charge neither, earlier and wrong
role as misses in late alerts. Static controls omit navigation terms.
Wrong rotates the paired pressure columns among helpers. Spread and
Shield add only separation or only linked opposing pressure respectively.
Flat drops interactions with the angles. Solo removes
backup from the pressure features. All controls are refitted separately. Realized rows give victim-team win rates.
Win rows are T-side Brier. Wins and win_rate on calls refer to the
victim team after correct calls and all calls respectively. Both counts
correct calls with both a helper death and shooter death to a helper
during the window. Outside counts correct loss calls when the first
helper death is attributed to a different enemy. In a tied loss keep
the earliest logged loss. Trade counts correct rescue calls after the
shooter kills the original victim. Alert forecasts and win forecasts
are evaluated at the impact, before either event. Raw predictions and examples stay local.
"""

from itertools import pairwise

import numpy as np
import pandas as pd
from quincecue16 import odds
from salalcue16 import OUT, read
from teakcue16 import stats
from ulmuscue16 import design, enriched, outcomes, probe


def race(z):
    with np.load(OUT / "popfire-local.npz") as f:
        t = f["events"]
    t = t[(t[:, 5] == 1) & (t[:, 4] == 1) & (t[:, 2] >= 0) & (t[:, 3] >= 0) & (t[:, 2] // 5 != t[:, 3] // 5)]
    n = len(z["r"])
    at = np.full((n, 2), 193)
    hero = np.full(n, -1)
    first = np.full(n, -1)
    shooter_lost = np.zeros(n, bool)
    external = np.zeros(n, bool)
    traded = np.zeros(n, bool)
    for q, (r, tick, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        a, b = np.searchsorted(t[:, 0], [r, r + 1])
        _, clock, src, dst, *_ = t[a:b].T
        dt = clock - tick
        now = (dt > 0) & (dt <= 192)
        positive = now & z["ally"][q, src] & (dst == i)
        negative = now & z["ally"][q, dst]
        at[q] = [dt[positive].min(initial=193), dt[negative].min(initial=193)]
        if positive.any():
            hero[q] = src[positive].item()
        if negative.any():
            first[q] = dst[negative & (dt == at[q, 1])][0]
            external[q] = src[negative & (dt == at[q, 1])][0] != i
        traded[q] = positive.any() and ((dt >= 0) & (dt < at[q, 0]) & (src == i) & (dst == j)).any()
        shooter_lost[q] = (now & (dst == i) & (src == j)).any()
    role = np.where(at[:, 0] == at[:, 1], 2, at.argmin(1))
    z.update(
        role=role,
        when=at.min(1),
        hero=hero,
        first=first,
        both=(at.max(1) < 193),
        self=shooter_lost,
        external=external,
        traded=traded,
    )
    print(
        "race",
        np.bincount(role),
        "early",
        np.bincount(role[at.min(1) < 64]),
        "ties",
        ((role == 2) & (at[:, 0] < 193)).sum(),
        flush=True,
    )


def inputs(z):
    c = z["x"][:, -1]
    n = len(c)
    r = np.arange(n)
    slot = np.arange(10)
    s = z["i"]
    v = z["j"]
    ally = z["ally"]
    live = z["live"]
    other = (s[:, None] // 5 == slot // 5) & (s[:, None] != slot) & live
    g = z["geom"].astype(float)
    shot = z["prior"][:, :, 0]
    hp = c[:, :, 5] / 100
    kit = c[:, :, 7] / 4500
    speed = np.linalg.norm(z["move"], axis=2)
    ready = (c[:, :, 8] > 0) & (c[:, :, 9] == 0) & (c[:, :, 14] <= 0) & live
    outgoing = g[r, :, s]
    incoming = g[r, s]
    pos = c[:, :, :3]
    near = np.exp(-np.linalg.norm(pos - pos[r, v, None], axis=2) / 400)
    origin = pos - pos[r, s, None]
    rays = origin / np.linalg.norm(origin, axis=2, keepdims=True).clip(min=1)
    cos = np.einsum("nik,njk->nij", rays, rays)
    angle = np.sqrt(np.maximum(0, (1 - cos) / 2)) * (slot[:, None] != slot[None, :])
    from_victim = angle[r, v]

    def peak(h):
        return (h * ally).max(1)

    def total(h):
        return (h * ally).sum(1)

    def strength(col):
        return (g[:, :, :, col] * other[:, :, None]).max(1)

    def resistance(col):
        return (g[:, :, :, col] * other[:, None, :]).max(2)

    basic = np.c_[
        s < 5,
        z["frame"].seconds.to_numpy(),
        z["died"],
        z["dmg"],
        ally.sum(1),
        other.sum(1),
        total(hp),
        total(kit),
        total(ready),
        total(shot),
        total(z["prior"][:, :, 3]),
        (other * hp).sum(1),
        (other * kit).sum(1),
        c[r, s][:, [5, 6, 7, 8, 9, 14]],
        speed[r, s],
        speed[r, v],
        hp[r, v],
        kit[r, v],
        peak(near),
        total(near),
        peak(speed),
        peak(outgoing[:, :, 3]),
        peak(outgoing[:, :, 1]),
        peak(incoming[:, :, 1]),
        peak(outgoing[:, :, 2]),
        peak(incoming[:, :, 2]),
        peak(outgoing[:, :, 0]),
        total(outgoing[:, :, 0]),
        peak(outgoing[:, :, 2] * ready),
        peak(strength(0)),
        peak(strength(2)),
        total(strength(2)),
        peak(strength(3)),
        peak(resistance(2)),
        peak(from_victim),
        peak(outgoing[:, :, 2] * hp),
    ]
    extra = np.c_[
        peak(outgoing[:, :, 4]),
        peak(outgoing[:, :, 5]),
        total(outgoing[:, :, 5]),
        peak(outgoing[:, :, 6]),
        peak(outgoing[:, :, 7]),
        peak(incoming[:, :, 5]),
        total(incoming[:, :, 5]),
        peak(incoming[:, :, 6]),
        peak(incoming[:, :, 7]),
        peak(strength(5)),
        total(strength(5)),
        peak(strength(6)),
        peak(strength(7)),
        peak(resistance(5)),
        peak(resistance(6)),
        total(resistance(5)),
        peak(outgoing[:, :, 6] * ready),
    ]
    marginal = np.c_[basic, extra]
    # Capability weights are fixed before fitting and bounded to [0,1].
    route = 0.35 * g[:, :, :, 5] + 0.30 * g[:, :, :, 6] + 0.20 * g[:, :, :, 7] + 0.15 * g[:, :, :, 2]
    force = route * (0.5 + 0.5 * ready[:, :, None]) * (0.6 + 0.4 * hp[:, :, None])
    help = force[r, :, s] * ally
    dual = help[:, :, None] * help[:, None, :] * (slot[:, None] != slot[None, :])
    spread = np.c_[
        peak(help),
        total(help),
        peak(help * from_victim),
        peak(help * from_victim * (~z["died"])[:, None]),
        peak(help * near),
        dual.max((1, 2)),
        (dual * angle).max((1, 2)),
        (dual * angle).sum((1, 2)),
    ]
    # For outside enemy k targeting helper h, can someone other than
    # h challenge k? Use best other return line and second-best when
    # h itself owns the best. Keep the victim if still alive.
    src = force.transpose(0, 2, 1) * other[:, :, None]
    best = np.sort(src, axis=2)
    backup = np.where(src == best[:, :, -1, None], best[:, :, -2, None], best[:, :, -1, None])
    inbound = force * other[:, :, None]
    # Original indexing [clock, enemy, helper].
    guard = (inbound * backup).max(1)
    open_threat = (inbound * (1 - backup)).max(1)
    contact = inbound.max(1)
    danger = force[r, s]
    counter = force[r, :, s]
    peer = np.tile(slot, (n, 1))
    for count in range(2, 5):
        k, l = np.where(ally & (ally.sum(1)[:, None] == count))
        peer[k, l] = np.roll(l.reshape(-1, count), 1, axis=1).ravel()

    def linked(target):
        risk = contact[r[:, None], target]
        left = open_threat[r[:, None], target]
        support = guard[r[:, None], target]
        return np.c_[
            peak(risk),
            peak(left),
            total(left),
            peak(support),
            peak(risk * help),
            peak(left * help),
            peak((1 - risk) * help),
            peak((1 - left) * help),
            peak(left * (1 - hp)),
            peak(left * (1 - counter)),
            peak(support * help),
            peak(risk * danger),
        ]

    shield = linked(np.tile(slot, (n, 1)))
    joint = np.c_[marginal, spread, shield]
    z.update(
        angle=peak(help * from_victim),
        risk=peak(open_threat * help),
        backup=peak(guard),
        two=dual.max((1, 2)),
        blocked=peak(outgoing[:, :, 0]) == 0,
    )
    return {
        "flat": np.c_[marginal, spread[:, [0, 1, 4, 5]], shield],
        "solo": np.c_[
            marginal,
            spread,
            shield[:, [0, 4, 6, 11]],
            total(contact),
            peak(contact * (1 - hp)),
            peak(contact * (1 - counter)),
        ],
        "static": basic,
        "marginal": marginal,
        "joint": joint,
        "wrong": np.c_[marginal, spread, linked(peer)],
        "spread": np.c_[marginal, spread],
        "shield": np.c_[marginal, shield],
    }


def forecasts(z, mat, split):
    role = z["role"]
    train, test = z["folds"][split]
    active = test.any(0)
    bank = {}
    for name, x in mat.items():
        if split != "strict" and name not in ("joint", "marginal"):
            continue
        p = np.zeros((len(role), 3))
        q = np.zeros_like(p)
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            mass = odds(x, a, b, role < 2)
            rescue = odds(x, a & (role < 2), b, role == 0)
            p[b] = np.c_[mass * rescue, mass * (1 - rescue), 1 - mass]
            if name in ("joint", "marginal"):
                for k in range(2):
                    q[b, k] = p[b, k] * odds(x, a & (role == k), b, z["when"] >= 64)
                q[b, 2] = 1 - q[b, :2].sum(1)
        bank[name] = p
        if name in ("joint", "marginal"):
            bank[name + "_late"] = q
        loss = ((np.eye(3)[role[active]] - p[active]) ** 2).sum(1)
        print(split, name, len(loss), round(loss.mean(), 7), flush=True)
    return active, bank


def value(z, mat, active, bank, split, rows):
    y = z["frame"].win.to_numpy(float)
    n = len(y)
    role = z["role"]
    sign = (2 * (z["j"] < 5) - 1).astype(float)
    s = z["i"]
    clock = z["frame"].seconds.to_numpy() / 115
    count = z["live"].reshape(n, 2, 5).sum(2)
    remaining = count[np.arange(n), z["j"] // 5]
    opposing = count[np.arange(n), z["i"] // 5]
    _, base = design(z)
    rich = enriched(z, base)
    matched = np.c_[rich, mat["joint"][:, 23:] * sign[:, None]]

    def candidate(target):
        d = sign * target
        return np.c_[
            d,
            d * z["died"],
            d * clock,
            d * (remaining == 1),
            d * (opposing == 1),
            d / (1 + abs(remaining - opposing)),
            d * z["x"][np.arange(n), -1, s, 5] / 100,
            d * z["risk"],
            d * z["angle"],
        ]

    plus = candidate(1)
    minus = candidate(-1)
    roles = np.stack(
        [np.c_[plus, np.zeros_like(plus)], np.c_[np.zeros_like(minus), minus], np.zeros((n, 2 * plus.shape[1]))], 1
    )
    predicted = {k: np.zeros(n) for k in ("direct", "rich", "matched")}
    price = np.zeros((n, 3))
    for a, b in zip(*z["folds"][split], strict=True):
        if not b.any():
            continue
        for key, x in [("direct", base), ("rich", rich), ("matched", matched)]:
            predicted[key][b] = odds(x, a, b, y)
        candidates = np.c_[np.repeat(matched[b], 3, axis=0), roles[b].reshape(-1, roles.shape[-1])]
        x = np.r_[np.c_[matched[a], roles[a, role[a]]], candidates]
        keep = np.arange(len(x)) < a.sum()
        price[b] = odds(x, keep, ~keep, np.r_[y[a], np.zeros(len(candidates))]).reshape(-1, 3)
    for key in ("marginal", "joint", "wrong", "static"):
        if key in bank:
            predicted[key] = (bank[key] * price).sum(1)
    predicted["swap"] = (bank["joint"][:, [1, 0, 2]] * price).sum(1)
    for key, ref in predicted.items():
        if key == "joint":
            continue
        a = (y[active] - ref[active]) ** 2
        b = (y[active] - predicted["joint"][active]) ** 2
        rows.append(
            dict(
                task="win",
                split=split,
                scope="all",
                model="joint",
                ref=key,
                n=len(a),
                events=y[active].sum(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                **stats(z["frame"].iloc[active], a - b),
            )
        )
        print("win", split, key, round(a.mean(), 7), round(b.mean(), 7), round(rows[-1]["series_low"], 7), flush=True)
    victim = np.where(sign > 0, y, 1 - y)
    point = np.where(sign[:, None] > 0, price, 1 - price)
    z["integrated"] = np.where(sign > 0, predicted["joint"], 1 - predicted["joint"])
    z["matched"] = np.where(sign > 0, predicted["matched"], 1 - predicted["matched"])
    for k, tag in enumerate(("rescue", "loss", "neither")):
        m = active & (role == k)
        rows.append(
            dict(
                task="realized",
                split=split,
                scope=tag,
                model="joint",
                n=m.sum(),
                events=victim[m].sum(),
                rate=victim[m].mean(),
                matched=np.where(sign > 0, predicted["matched"], 1 - predicted["matched"])[m].mean(),
                rescue=point[m, 0].mean(),
                loss=point[m, 1].mean(),
                neither=point[m, 2].mean(),
                both=z["both"][m].sum(),
                self_return=z["self"][m].sum(),
            )
        )


def evaluate(z, active, bank, split, rows):
    role = z["role"]
    when = z["when"]
    frame = z["frame"]
    win = frame.win.to_numpy() == (z["j"] < 5)
    group = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    for horizon, post in [("all", ""), ("late", "_late")]:
        y = np.where((when < 64) & (horizon == "late"), 2, role)
        obs = np.eye(3)[y]
        p = bank["joint" + post]
        np.testing.assert_allclose(p[active].sum(1), 1)

        def losses(q, obs=obs):
            return {
                "brier": ((q - obs) ** 2).sum(1),
                "nll": -(np.log(q.clip(min=1e-10)) * obs).sum(1),
                "race": (q[:, 2] - obs[:, 2]) ** 2,
                "direction": (q[:, 0] / q[:, :2].sum(1).clip(min=1e-12) - obs[:, 0]) ** 2,
                "rescue": (q[:, 0] - obs[:, 0]) ** 2,
                "loss": (q[:, 1] - obs[:, 1]) ** 2,
            }

        score = losses(p)
        for name in bank:
            if name.startswith("joint") or name.endswith("_late") != (horizon == "late"):
                continue
            base = losses(bank[name])
            for scope, mask in [
                ("all", active),
                ("blocked", z["blocked"]),
                ("unblocked", ~z["blocked"]),
                ("fatal", z["died"]),
                ("nonfatal", ~z["died"]),
                ("multiple", z["ally"].sum(1) > 1),
                ("single", z["ally"].sum(1) == 1),
                ("double", z["two"] >= 0.02),
                ("uncovered", z["risk"] >= 0.05),
            ]:
                if scope != "all" and (split != "strict" or name != "marginal"):
                    continue
                for task, v in score.items():
                    if scope != "all" and task != "brier":
                        continue
                    m = active & mask & ((y != 2) if task == "direction" else True)
                    if not m.any():
                        continue
                    a, b = base[task][m], v[m]
                    rows.append(
                        dict(
                            task=task,
                            split=split,
                            horizon=horizon,
                            model="joint",
                            ref=name.removesuffix("_late"),
                            scope=scope,
                            n=m.sum(),
                            events=(y[m] == 0).sum(),
                            losses=(y[m] == 1).sum(),
                            base=a.mean(),
                            score=b.mean(),
                            gain=(a - b).mean(),
                            **stats(frame.iloc[m], a - b),
                        )
                    )
                    if scope == "all" and task == "brier":
                        print(
                            "result",
                            horizon,
                            name,
                            round(rows[-1]["gain"], 7),
                            round(rows[-1]["series_low"], 7),
                            round(rows[-1]["series_high"], 7),
                            flush=True,
                        )
        for event, tag in enumerate(("rescue", "loss")):
            for key in ("joint", "marginal"):
                q = bank[key + post][:, event]

                def first(level, q=q):
                    sel = np.flatnonzero(active & (q >= level))
                    k = sel[np.lexsort((z["j"][sel], z["i"][sel], -q[sel], z["tick"][sel], group[sel]))]
                    return k[np.unique(group[k], return_index=True)[1]]

                def call(scope, level, q=q, first=first, event=event, tag=tag, horizon=horizon, key=key, y=y):
                    m = first(level)
                    if not len(m):
                        return
                    good = m[y[m] == event]
                    rows.append(
                        dict(
                            task="call",
                            scope=scope,
                            split=split,
                            horizon=horizon,
                            event=tag,
                            model=key,
                            n=len(m),
                            events=len(good),
                            rate=len(good) / len(m),
                            forecast=q[m].mean(),
                            threshold=level,
                            lead=np.median(when[good]) / 64 if len(good) else np.nan,
                            one_second=(when[good] >= 64).sum(),
                            opposite=(y[m] == 1 - event).sum(),
                            early=(when[m] < 64).sum(),
                            neither=(role[m] == 2).sum(),
                            both=z["both"][good].sum(),
                            wins=win[good].sum(),
                            win_rate=win[m].mean(),
                            win_matched=z["matched"][m].mean(),
                            win_integrated=z["integrated"][m].mean(),
                            win_matched_right=z["matched"][good].mean() if len(good) else np.nan,
                            win_integrated_right=z["integrated"][good].mean() if len(good) else np.nan,
                            outside=(z["external"][good] & (event == 1)).sum(),
                            trade=(z["traded"][good] & (event == 0)).sum(),
                            hidden=z["blocked"][good].sum(),
                        )
                    )
                    if split == "strict" and key == "joint" and scope == "volume250":
                        hi = m[np.argsort(-q[m])]
                        for row in np.r_[
                            hi[:1],
                            hi[y[hi] == event][:1],
                            hi[(y[hi] != event)][:1],
                            hi[z["both"][hi]][:1],
                            hi[z["external"][hi] & (y[hi] == event)][:1],
                            hi[win[hi] & (y[hi] == event)][:1],
                        ]:
                            print(
                                "example",
                                tag,
                                horizon,
                                z["r"][row],
                                z["tick"][row],
                                z["i"][row],
                                z["j"][row],
                                round(q[row], 4),
                                role[row],
                                when[row],
                                z["hero"][row],
                                z["first"][row],
                                win[row],
                                flush=True,
                            )

                for level in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7] if split == "strict" else [0.2, 0.4]:
                    call("first", level)
                if split == "strict":
                    top = np.zeros(group.max() + 1)
                    np.maximum.at(top, group[active], q[active])
                    call("volume250", np.sort(top)[-250])
                    edges = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
                    for lo, hi in pairwise(edges):
                        m = active & (q >= lo) & (q < hi)
                        if m.any():
                            rows.append(
                                dict(
                                    task="calibration",
                                    scope="all",
                                    split=split,
                                    horizon=horizon,
                                    event=tag,
                                    model=key,
                                    n=m.sum(),
                                    events=(y[m] == event).sum(),
                                    threshold=lo,
                                    rate=(y[m] == event).mean(),
                                    forecast=q[m].mean(),
                                )
                            )


def main():
    z = read()
    outcomes(z)
    probe(z)
    race(z)
    mat = inputs(z)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        active, bank = forecasts(z, mat, split)
        value(z, mat, active, bank, split, rows)
        evaluate(z, active, bank, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "xyliacue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
