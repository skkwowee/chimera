"""Spodumene. Can a second survivor interrupt an imminent fight?

Development spectator replay, half a second after an opposing firearm
death. Follow the quiet eligible survivor closest to the original killer
(Prehnite criteria) and that survivor's living teammate closest to the
killer, even when already involved. Choose exactly one trio per clock.
All choices use only the current replay. No player-knowledge claim.

Primary: first opposing gun HP involving that killer in the next 96
ticks. Four exclusive directions (helper deals, helper takes, focal
deals, focal takes), else none, including ties, other players and early
ends. Summed five-class Brier, against motion-rich static helper rays
with full Andradite projection for the focal pair. Hold aim, smoke and
flash fixed while projecting both bodies with clipped .25s velocity.
Matched controls freeze, reverse, age or substitute ONLY helper velocity
in its projections, including when the killer stops. Additional direct
binary targets for clean warnings and helper trade, keeping negatives.
Strict refits exclude event, teams and map. Bootstrap fixed predictions
by series. Positive differences reduce loss except alert calibration
(observed minus predicted). First crossing per round. Relative timing
and survival associations cannot identify intent or causal rescue.

Quiet requires no helper shot since death and no current estimated
helper screen of the killer. Clean lead counts ticks until any shot
by the three or gun HP involving them. Durable requires the helper
deal first, kill the original killer and both allies remain alive
through the horizon or early end. Rescued only means helper first
and focal survives. For exploratory opening calls, use current
blocked head ray becoming clear under joint motion in the next
.25 or .625s (a geometry proxy, no orientation requirement).
Move_only excludes openings possible with a stationary helper.
First per round, score aggregate chance of helper dealing OR taking
the first HP. Wins and trade in all call rows refer to positive
outcomes only. The opening analysis follows exploratory inspection
of overall results and requires fresh replication.
"""

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from andraditeview16 import projection
from camelliaview16 import first
from dahliaview16 import load, norm
from hiddeniteview16 import inputs, setup
from history16 import OUT
from prehniteview16 import data, gear, hp
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def cohort():
    d, t, y, f, z = data()
    table, _ = inputs(t, y, f, z)
    i, k = t["i"], z["killer"]
    ix = np.arange(len(i))
    dist = norm(z["now"][:, :, :3] - z["now"][ix, k, None, :3])
    eligible = t["live"] & (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None])
    assert eligible.any(1).all()
    h = np.where(eligible, dist, np.inf).argmin(1)
    order = np.lexsort((i, dist[ix, i], t["tick"], t["r"]))
    _, a = np.unique(np.c_[t["r"], t["tick"]][order], axis=0, return_index=True)
    a = order[a]
    event, ev = load()
    idx = {(r, c): j for j, (r, c) in enumerate(zip(event["r"], event["tick"], strict=True))}
    r = t["r"][a]
    clock = t["tick"][a]
    pos = np.array([idx[key] for key in zip(r, clock - 32, strict=True)])
    arms = np.c_[i[a], h[a], k[a]]
    x = tracks(event)[pos[:, None, None], np.array([3, 5, 7])[None, :, None], arms[:, None, :]]
    np.testing.assert_array_equal(x[:, 2, 0], t["own"][a, 3])
    assert np.all(x[:, 2, :, 5] > 0)
    q = dict(r=r, tick=clock, seconds=t["seconds"][a], arms=arms, win=y["win"][a], seen=z["geom"][a, h[a], k[a], 3] > 0)
    base = np.c_[table[a], z["geom"][a, h[a], k[a]], z["geom"][a, k[a], h[a]], gear(x[:, 2, 1]), hp(x[:, 2, 1, 5])]
    return d, q, base, x, ev


def labels(q, ev):
    r, clock = q["r"], q["tick"]
    n = len(r)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    target = np.zeros((n, 4))
    prior = np.zeros((n, 3, 4))
    lag = np.full(n, 999)
    delay = np.full((n, 3), 999)
    moment = np.full(n, 999)
    survive = np.ones((n, 2), bool)
    trade = np.zeros(n, bool)
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, v, gun, kind, hp0 = ev[a:b].T
        dt = tick - clock[j]
        future = (dt > 0) & (dt <= 96)
        death = future & (kind == 1)
        shot = (gun == 1) & (kind == 2)
        hurt = (gun == 1) & (kind == 0) & (s >= 0) & (v >= 0) & (s // 5 != v // 5) & (hp0 > 0)
        i, h, k = q["arms"][j]
        for m, p in enumerate([i, h, k]):
            prior[j, m] = [(shot & (s == p) & (dt <= 0) & (dt > -window)).sum() / 3 for window in (8, 32, 64)] + [
                (hurt & (v == p) & (dt <= 0) & (dt > -32)).any()
            ]
            delay[j, m] = dt[future & shot & (s == p)].min(initial=999)
        survive[j] = [not (death & (v == p)).any() for p in [i, h]]
        trade[j] = (death & (v == k) & (s == h) & (gun == 1)).any()
        moment[j] = dt[hurt & future & ((v == i) | (s == i) | (v == h) | (s == h) | (v == k) | (s == k))].min(
            initial=999
        )
        dmg = hurt & future & ((v == k) | (s == k))
        lag[j] = dt[dmg].min(initial=999)
        pairs = np.unique(np.c_[s, v][dmg & (dt == lag[j])], axis=0)
        if len(pairs) == 1:
            for col, pair in enumerate([(h, k), (k, h), (i, k), (k, i)]):
                target[j, col] = np.array_equal(pair, pairs[0])
    assert (target.sum(1) <= 1).all()
    clean = np.minimum(moment, delay.min(1))
    q.update(lag=lag, delay=delay, survive=survive, trade=trade, clean=clean, quiet=prior[:, 1, 1] == 0)
    # No earlier gun HP involving them, no shot by the trio.
    return np.c_[
        target,
        target[:, 0] * trade * survive.all(1),
        target[:, 0] * (clean >= 32),
        target[:, 0] * (clean >= 64),
        target[:, 0] * survive[:, 0],
        target[:, 3] * (clean >= 32),
    ], prior.reshape(n, -1)


def design(d, q, x, base, prior):
    delta = np.diff(x[:, :, :, :3], axis=1)
    delta[:, :, :, 2] = 0
    delta *= np.minimum(1, 65 / norm(delta).clip(min=1))[..., None]
    previous, now = delta[:, 0], delta[:, 1]
    n = len(x)
    p = np.concatenate([x[:, :, [arm, 2]] for arm in [0, 1]])
    meta = {k: np.tile(q[k], 2) for k in ("r", "seconds")}
    moves = {}
    for key, v in dict(
        forward=now[:, 1], reverse=-now[:, 1], stale=previous[:, 1], substitute=now[:, 0], hold=np.zeros_like(now[:, 1])
    ).items():
        moves[key] = np.concatenate([now[:, [0, 2]], np.stack([v, now[:, 2]], axis=1)])
    here, ray = projection(d, meta, p, moves)
    q.update(current=here[n:, 0] > 0, opened=meta["opens"][n:], held=ray["hold"][n:, :, 0, 0].any(1))
    extra = []
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        dr = x[:, 2, b, :3] - x[:, 2, a, :3]
        distance = norm(dr)
        unit = dr / distance[:, None].clip(min=1)
        cross = np.c_[-unit[:, 1], unit[:, 0], unit[:, 2]]
        extra.extend([np.exp(-distance / 600), distance.clip(0, 3000) / 1500])
        for arm in (a, b):
            v = now[:, arm]
            extra.extend([norm(v) / 65, (v * unit).sum(1) / 65, (v * cross).sum(1) / 65])
    common = np.c_[base, prior, here[:n], here[n:], *extra, ray["forward"][:n].reshape(n, -1)]
    designs = dict(static=common)
    for key, m in ray.items():
        helper = m[n:].reshape(n, -1)
        designs[key] = np.c_[common, helper]
    return designs


def fit(d, q, target, forms):
    folds, g, _, _ = setup(d, q)
    linked = target[:, :4].sum(1) > 0
    scores = {k: {} for k in folds}
    for name, x in forms.items():
        out = ridge(x, target, q["r"] >= 0, g, folds, 75, True)
        order = ridge(x, target[:, :4], linked, g, folds, 65, True)
        for split, p in out.items():
            p = p.clip(0, 1)
            p[:, :4] /= p[:, :4].sum(1, keepdims=True).clip(min=1)
            role = order[split].clip(1e-6, 1)
            role /= role.sum(1, keepdims=True)
            scores[split][name] = (p, role)
    return scores


def metrics(d, q, y, models, rows):
    r = q["r"]
    linked = y[:, :4].sum(1) > 0
    for split, forms in models.items():
        p = forms["forward"][0]
        for scope, ok in dict(
            all=r >= 0,
            quiet=q["quiet"] & ~q["seen"],
            opening=~q["current"] & q["opened"],
            blocked=~q["current"],
            linked=linked,
        ).items():
            if split != "strict" and scope not in ("all", "linked"):
                continue
            ci = bootstrap(d, r[ok])
            diffs = {}
            for name, (pred, role) in forms.items():
                err = pred - y
                diffs[name] = {}
                for k, label in enumerate(
                    ["help", "expose", "self", "punish", "durable", "half", "long", "rescued", "late_punish"]
                ):
                    diffs[name][label] = err[:, k] ** 2
                delta = err[:, :4]
                who = role - y[:, :4]
                fixed = p[:, :4].sum(1, keepdims=True) * role - y[:, :4]
                diffs[name].update(
                    race=(delta**2).sum(1) + delta.sum(1) ** 2,
                    fixed=(fixed**2).sum(1) + fixed.sum(1) ** 2,
                    conditional=(who**2).sum(1),
                    any=delta.sum(1) ** 2,
                )
            for name in forms:
                if name == "forward":
                    continue
                for j, label in enumerate(diffs[name]):
                    if (scope == "linked") != (label == "conditional"):
                        continue
                    if scope not in ("linked", "all") and label not in ("race", "help", "expose"):
                        continue
                    if split != "strict" and name not in ("static", "hold"):
                        continue
                    a = diffs["forward"][label][ok]
                    b = diffs[name][label][ok]
                    obs = y[ok, j] if j < y.shape[1] else linked[ok]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=label,
                            ref=name,
                            n=len(a),
                            events=int(obs.sum()),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def alerts(d, q, y, models, rows):
    r = q["r"]
    for name in ("forward", "static", "hold"):
        pred = models["strict"][name][0]
        for j, label in [(0, "help"), (1, "expose"), (3, "punish"), (4, "durable"), (5, "half"), (6, "long")]:
            prob = pred[:, j]
            for cut in [0.10, 0.20, 0.40] if j < 4 else [0.03, 0.05, 0.10]:
                a = first(r, q["tick"], prob, prob >= cut)
                if len(a) < 10:
                    continue
                hit = a[y[a, j] > 0]
                miss = a[y[a, j] == 0]
                rows.append(
                    dict(
                        split="calls",
                        scope=name,
                        task=label,
                        cut=cut,
                        n=len(a),
                        events=len(hit),
                        rounds=len(np.unique(r)),
                        pred=prob[a].mean(),
                        rate=y[a, j].mean(),
                        lag=np.median(q["lag"][hit]) / 64 if len(hit) else np.nan,
                        slow=(q["lag"][hit] >= 64).sum(),
                        clean=(q["clean"][hit] >= 64).sum(),
                        half=(q["clean"][hit] >= 32).sum(),
                        trade=q["trade"][hit].sum(),
                        both=q["survive"][hit].all(1).sum(),
                        wins=q["win"][hit].sum(),
                        **bootstrap(d, r[a])(y[a, j] - prob[a]),
                    )
                )
                if name == "forward" and cut == 0.20 and j < 2:
                    gap = prob - models["strict"]["hold"][0][:, j]
                    for subset in [hit[q["clean"][hit] >= 64], hit[q["clean"][hit] >= 32], hit, miss]:
                        if not len(subset):
                            continue
                        i = subset[gap[subset].argmax()]
                        row = d.iloc[r[i]]
                        print(
                            label,
                            row.pair,
                            row["map"],
                            row["round"],
                            q["tick"][i],
                            q["arms"][i] + 1,
                            "p",
                            round(prob[i], 4),
                            "hold",
                            round(prob[i] - gap[i], 4),
                            "result",
                            y[i, :4],
                            "lag",
                            q["lag"][i],
                            "fire",
                            q["delay"][i],
                            "trade",
                            q["trade"][i],
                            "alive",
                            q["survive"][i],
                            "win",
                            q["win"][i],
                            "r",
                            r[i],
                            flush=True,
                        )


def openings(d, q, y, models, rows):
    r = q["r"]
    flag = (~q["current"]) & q["opened"]
    quiet = q["quiet"] & ~q["seen"]
    target = y[:, :2].sum(1)
    for scope, use in dict(
        opening=flag, move_only=flag & ~q["held"], quiet=flag & quiet, quiet_move_only=flag & quiet & ~q["held"]
    ).items():
        a = first(r, q["tick"], np.zeros(len(r)), use)
        if len(a) < 10:
            continue
        hit = a[target[a] > 0]
        for name in ("forward", "hold", "static"):
            p = models["strict"][name][0][:, :2].sum(1)
            rows.append(
                dict(
                    split="opening_calls",
                    scope=scope,
                    ref=name,
                    task="helper_pair",
                    n=len(a),
                    events=len(hit),
                    rounds=len(np.unique(r)),
                    pred=p[a].mean(),
                    rate=target[a].mean(),
                    lag=np.median(q["lag"][hit]) / 64 if len(hit) else np.nan,
                    slow=(q["lag"][hit] >= 64).sum(),
                    half=(q["clean"][hit] >= 32).sum(),
                    clean=(q["clean"][hit] >= 64).sum(),
                    trade=q["trade"][hit].sum(),
                    both=q["survive"][hit].all(1).sum(),
                    wins=q["win"][hit].sum(),
                    dealt=y[a, 0].sum(),
                    taken=y[a, 1].sum(),
                    durable=y[a, 4].sum(),
                    **bootstrap(d, r[a])(target[a] - p[a]),
                )
            )


def main():
    d, q, base, x, ev = cohort()
    print("clocks", len(base), flush=True)
    target, prior = labels(q, ev)
    forms = design(d, q, x, base, prior)
    models = fit(d, q, target, forms)
    rows = []
    metrics(d, q, target, models, rows)
    alerts(d, q, target, models, rows)
    openings(d, q, target, models, rows)
    pd.DataFrame(rows).to_csv(OUT / "spodumeneview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
