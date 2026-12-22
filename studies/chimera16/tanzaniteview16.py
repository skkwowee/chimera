"""Tanzanite. Which of two quiet teammates breaks silence first?

Development spectator audit using friendly telemetry and simulated reports.
Freeze 32 ticks after a gun death. Monazite quiet players have no own
gunfire or cross-side firearm HP exchange since then and no estimated
opponent screen at either endpoint. Take the closest eligible pair on
each side, tie by slot. Neither player is the killer. Sides may share a
clock. No required future survival or action. First gunfire by either
over the next 96 ticks, tie or absence scores zero for both. Primary:
squared error on signed contrast (+1 A, -1 B, 0 neither) from motion and
actor-specific unsigned reports vs adding directional alignment. Pair
sums and differences separately refit, no identities. The difference
score isolates naming from general exchange frequency. Positive gain
reduces loss except call calibration (observed minus forecast).

Reports are replay estimates, not evidence that either heard. Drop
125ms channels near same-type friendly activity. Cutoffs 1100/2000u
step/gun, 8Hz pose interpolation through pause. No wall propagation
or masking except friendly veto. Compare same reports in earlier
heading, same event timing/counts with nearby ally's bearings, and
temporal halves. No hidden position or emitter identity features.
The ally-bearing control samples at the other ear then expresses
bearings in this player's orientation. Receiver translation, acoustic
range and bearing all change. Opponent identities used ONLY in
outcome audits. Full adds continuous and binned angle relative to current
yaw plus change from initial heading. Reaction terms cannot show intent.

First gunfire plus later outgoing-first exchange and survival is
effective. Same-tick outgoing allowed. No prior damage to either or
shot by either through the lead requirement for half/long. First calls
per round, earliest threshold crossing, ties by forecast then order.
Strict holds out both teams, tournament and map. Series intervals
fix fits. Distinct clocks overlap. Development folds only. Columns
brier/base store squared contrast error except joint rows (three-way
Brier). Coarse only uses the forward 90 degree sector. Timing compares
keeping only the first or last quarter's direction with all counts.
Descriptive contrasts require reports of the indicated type for both
players and exactly one turning from outside to within 45 degrees
(>=15 degrees improvement) relative to an early report, from
ticks 16 to 32. Prior instead measures pre-kill turn, held means
within 45 degrees at ticks 16 and 32. Comparison is with their peer
within that pair. They may have different sources and event timing. The separate
shared_event audit restricts both to the exact same first qualifying
message of that type at the same tick and source (earliest eligible
raw event must match across the two). Shared_hit adds a requirement
that the effective player's first outgoing victim emitted that report.
Neither raw event identity nor emitter used for selecting alerts.
The separate exploratory 'observer' diagnostic adds hidden opposing
geometry, current and old pose, health, alignment and proximity
at pause to BOTH predictors. It tests whether some signal remains
once nearest threat is known. Never used for calling or player advice.
Effective refers to individual involvement, not causality. Missing
step demos count as no report, covered omits those. A controlled
discharge does not establish whether a player saw or heard anything.
Calls include first chosen player or other teammate success. Long
requires a full second until either shoots or exchanges firearm HP.
Paired_call gain = Full minus named listener accuracy on identical
first Full threshold calls. Joint uses a clipped decomposition (independent total and contrast).
Signed MSE is evaluated before the joint forecast clipping.
"""

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT
from monaziteview16 import features, sample
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def pairs(t):
    key = np.c_[t["r"], t["tick"], t["i"] // 5]
    _, g = np.unique(key, axis=0, return_inverse=True)
    pool = np.full((g.max() + 1, 5), -1)
    pool[g, t["i"] % 5] = np.arange(len(g))
    u, v = np.triu_indices(5, k=1)
    a, b = pool[:, u], pool[:, v]
    xyz = t["own"][:, -1, :3]
    best = np.where((a >= 0) & (b >= 0), norm(xyz[a] - xyz[b]), np.inf)
    i = np.flatnonzero(np.isfinite(best.min(1)))
    j = best.argmin(1)[i]
    return np.c_[a[i, j], b[i, j]]


def cue(z):
    e, ev = load()
    allx = tracks(e)
    idx = {(r, c): j for j, (r, c) in enumerate(zip(e["r"], e["tick"], strict=True))}
    r = z["r"]
    base = z["tick"] - 32
    event = np.array([idx[k] for k in zip(r, base, strict=True)])
    n = len(r)
    # player, sampling ear, channel, quarter, features
    x = np.zeros((n, 2, 2, 2, 2, 6), np.float32)
    crossed = np.zeros((n, 2, 2, 3), bool)
    emitted = np.zeros((n, 2, 2, 10), bool)
    first_index = np.full((n, 2, 2), -1)
    common_src = np.full((n, 2, 2), -1)
    first_cross = np.zeros_like(crossed)
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, s, _, gun, kind, _ = ev[a:b].T
        dt = tick - base[j]
        mask = (dt > 0) & (dt <= 32) & (s >= 0) & (((kind == 2) & (gun == 1)) | (kind == 3))
        if not mask.any():
            continue
        src = s[mask]
        at = dt[mask]
        ch = (kind[mask] == 2).astype(int)
        cell = 4 * ch + (at - 1) // 8
        k = 3 + at // 8
        weight = (at % 8)[:, None, None] / 8
        f = allx[event[j]]
        pos = f[k, :, :3] * (1 - weight) + f[np.minimum(7, k + 1), :, :3] * weight
        for ear, h in enumerate(z["i"][j]):
            delta = pos[np.arange(len(k)), src] - pos[:, h]
            near = (src != h) & (norm(delta) <= np.where(ch, 2000, 1100))
            blocked = np.bincount(cell[near & (src // 5 == h // 5)], minlength=8) > 0
            ok = near & ~blocked[cell]
            if not ok.any():
                continue
            angle = np.degrees(np.arctan2(delta[ok, 1], delta[ok, 0]))
            q = ch[ok]
            half = (at[ok] - 1) // 16
            emitted[j, ear, q, src[ok]] = True
            for l, p in enumerate(z["i"][j]):
                prev, zero, mid, now = f[[1, 3, 5, 7], p, 3]

                def focus(yaw, angle=angle):
                    return np.abs((angle - yaw + 180) % 360 - 180)

                err = focus(now)
                old = focus(zero)
                if l == ear:
                    miderr = focus(mid)
                    prior = focus(prev)
                    chosen = np.zeros(len(q), bool)
                    for c in (0, 1):
                        selected = np.flatnonzero((half == 0) & (q == c))
                        if not len(selected):
                            continue
                        active = selected[at[ok][selected].argmin()]
                        first_index[j, l, c] = np.flatnonzero(ok)[active]
                        common_src[j, l, c] = src[ok][active]
                        chosen[active] = True
                    for out, rule in enumerate(
                        [
                            (miderr >= 45) & (err < 45) & (miderr - err >= 15),
                            (prior >= 45) & (old < 45) & (prior - old >= 15),
                            (miderr < 45) & (err < 45),
                        ]
                    ):
                        crossed[j, l, q[(half == 0) & rule], out] = True
                        first_cross[j, l, q[chosen & rule], out] = True
                values = np.stack(
                    [
                        err < 45,
                        err < 15,
                        np.exp(-err / 30),
                        np.exp(-old / 30),
                        np.maximum(0, old - err) / 90,
                        np.maximum(0, focus(prev) - old) / 90,
                    ],
                    axis=1,
                )
                np.maximum.at(x[j, l, int(l != ear)], (q, half), values)
    # Observer-only coverage check, no conditioning on a later event.
    pose = allx[event, 7]
    prev = allx[event, 3]
    other = (np.arange(10)[None, :] // 5 != z["i"][:, 0, None] // 5) & (pose[:, :, 5] > 0)
    indexes = np.arange(n)
    audit = []
    for actor in z["i"].T:
        vals = []
        for frame in [pose, prev]:
            rel = frame[:, :, :3] - frame[indexes, actor, None, :3]
            distance = norm(rel)
            angular = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]))
            err = np.abs((angular - frame[indexes, actor, None, 3] + 180) % 360 - 180)
            incoming = np.abs((angular - frame[:, :, 3]) % 360 - 180)
            proximity = np.exp(-distance / 700)
            facing = np.exp(-err / 25)
            watching = np.exp(-incoming / 25)
            values = np.stack(
                [
                    proximity,
                    facing,
                    watching,
                    facing * proximity,
                    watching * proximity,
                    facing * watching * proximity,
                    (err < 45) * proximity,
                    (incoming < 45) * proximity,
                    proximity * (frame[:, :, 5] / 100),
                ],
                2,
            )
            nearest = np.where(other, distance, np.inf).argmin(1)
            vals.extend([(values * other[:, :, None]).max(1), values[indexes, nearest]])
        audit.append(np.column_stack(vals))
    z["crossed"] = crossed
    z["shared"] = (first_index[:, 0] == first_index[:, 1]) & (first_index[:, 0] >= 0)
    z["same_event"] = first_cross
    z["emitter"] = common_src
    return x, emitted, np.stack(audit, axis=1)


def dataset():
    d, t, y = sample()
    a = pairs(t)
    cols = features(t)
    r = t["r"][a[:, 0]]
    z = dict(r=r, i=t["i"][a], tick=t["tick"][a[:, 0]], same=t["same"][a[:, 0]], team=t["team_screen"][a[:, 0]])
    signal, emitted, observer = cue(z)
    np.testing.assert_array_equal(emitted.any(-1), t["own_signal"][a].any((-1, -2)))
    z["activity"] = emitted.any(-1)
    z["early"] = signal[:, :, 0, :, 0, :].any(-1)
    z["both"] = z["activity"].any(2).all(1)
    fire = y["fire"][a]
    who = y["who"][a]
    z["who"] = who
    lag = np.where(y["lag"][a] > 0, y["lag"][a], 999)
    opening = (fire < fire[:, ::-1]) & (fire <= 96)
    clean = np.minimum(lag.min(1), fire.min(1))[:, None]
    outgoing = (y["role"][a] == 1) & (lag >= fire) & (lag <= 96)
    effective = opening & outgoing & ~y["death"][a]
    source = (emitted.any(2) & (np.arange(10) == who[:, :, None])).any(2)
    z.update(
        lag=lag,
        fire=fire,
        clean=clean[:, 0],
        win=y["win"][a[:, 0]],
        effective=effective,
        source=source,
        death=y["death"][a],
    )
    labels = dict(
        first=opening,
        half=opening & (clean >= 32),
        long=opening & (clean >= 64),
        effective=effective,
        source=effective & source,
        only=opening & (fire[:, ::-1] > 96),
        hurt=opening & y["death"][a],
    )
    base = cols["counts"][a]
    full = signal[:, :, 0]
    n = len(r)

    def flat(x):
        return x.reshape(n, 2, -1)

    def add(x):
        return np.concatenate([base, flat(x)], axis=2)

    forms = dict(
        state=cols["state"][a],
        counts=base,
        full=add(full[..., :5]),
        wrong=add(signal[:, :, 1, ..., :5]),
        early=add(full[:, :, :, :1, :5]),
        late=add(full[:, :, :, 1:, :5]),
        gun=add(full[:, :, 1, :, :5]),
        step=add(full[:, :, 0, :, :5]),
        static=add(full[..., :4]),
        earlier_turn=add(full[..., [0, 1, 2, 3, 5]]),
        initial=add(full[..., 3]),
        coarse=add(full[..., 0]),
        observer=add(observer),
        observer_full=np.concatenate([base, observer, flat(full[..., :5])], axis=2),
        observer_step=np.concatenate([base, observer, flat(full[:, :, 0, :, :5])], axis=2),
        observer_gun=np.concatenate([base, observer, flat(full[:, :, 1, :, :5])], axis=2),
    )
    return d, z, forms, labels


def fit(d, z, forms, labels):
    r = z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, j, g = np.unique(demo, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[j]]
    folds = dict(
        strict=list(partners(d, r[j], 0, "both", True)),
        teams=list(partners(d, r[j], 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    diff, anywhere = np.stack(list(labels.values()), axis=2).astype(float).transpose(1, 0, 2)
    signed = diff - anywhere
    total = diff + anywhere
    result = {split: {} for split in folds}
    for key, x in forms.items():
        choice = ridge(x[:, 0] - x[:, 1], signed, r >= 0, g, folds, 45, False)
        both = ridge((x[:, 0] + x[:, 1]) / 2, total, r >= 0, g, folds, 65, True)
        for split in folds:
            s = choice[split].clip(-1, 1)
            prob = both[split].clip(0, 1)
            p = np.stack([prob + s, prob - s], axis=1).clip(0, 2) / 2
            p /= p.sum(1, keepdims=True).clip(min=1)
            result[split][key] = (s, p)
    return result, signed


def evaluate(d, z, labels, results, signed, rows):
    r = z["r"]
    events = np.load(OUT / "popfire-local.npz")["events"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()
    coverage = np.isin(demo[r], demo[events[events[:, 5] == 3, 0]])
    signal = z["activity"]
    scopes = dict(
        all=r >= 0,
        covered=coverage,
        both=z["both"],
        exclusive=signal.any(2).sum(1) == 1,
        same=z["same"],
        lost=~z["same"],
        no_team=~z["team"],
        gun=signal[:, :, 1].any(1),
        step_only=signal[:, :, 0].any(1) & ~signal[:, :, 1].any(1),
    )
    for split, preds in results.items():
        for scope, q in scopes.items():
            if split != "strict" and scope != "all":
                continue
            ci = bootstrap(d, r[q])
            for j, (target, y) in enumerate(labels.items()):
                if scope != "all" and target != "first":
                    continue
                for name in preds:
                    if (
                        name.startswith("observer")
                        or name == "full"
                        or (
                            (scope != "all" or split != "strict" or target != "first")
                            and name not in ("counts", "wrong", "state", "static")
                        )
                    ):
                        continue
                    a = preds["full"][0][q, j]
                    b = preds[name][0][q, j]
                    obs = signed[q, j]
                    aa = (a - obs) ** 2
                    bb = (b - obs) ** 2
                    event = obs != 0
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=target,
                            ref=name,
                            n=len(a),
                            events=event.sum(),
                            brier=aa.mean(),
                            base=bb.mean(),
                            hit=(np.sign(a[event]) == obs[event]).mean(),
                            control=(np.sign(b[event]) == obs[event]).mean(),
                            **ci(bb - aa),
                        )
                    )
                    if scope == "all" and name == "counts":

                        def err(label, preds=preds, j=j, y=y):
                            e = preds[label][1][:, :, j] - y
                            return (e**2).sum(1) + e.sum(1) ** 2

                        pa, pb = err("full"), err(name)
                        rows.append(
                            dict(
                                split=split,
                                scope="joint",
                                task=target,
                                ref=name,
                                n=len(a),
                                events=event.sum(),
                                brier=pa.mean(),
                                base=pb.mean(),
                                **ci(pb - pa),
                            )
                        )


def diagnostics(d, z, labels, results, signed, rows):
    r = z["r"]
    ci = bootstrap(d, r)
    for split, preds in results.items():
        for ref in ["observer", "observer_step", "observer_gun"]:
            for j, target in enumerate(labels):
                if target not in ("first", "effective", "long", "half"):
                    continue
                a = preds["observer_full"][0][:, j]
                b = preds[ref][0][:, j]
                y = signed[:, j]
                event = y != 0
                aa = (a - y) ** 2
                bb = (b - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope="observer",
                        task=target,
                        ref=ref,
                        n=len(y),
                        events=event.sum(),
                        brier=aa.mean(),
                        base=bb.mean(),
                        hit=(np.sign(a[event]) == y[event]).mean(),
                        control=(np.sign(b[event]) == y[event]).mean(),
                        **ci(bb - aa),
                    )
                )
    for c, channel in enumerate(["step", "gun"]):
        for ix, phase in enumerate(["turn", "prior", "held"]):
            cue = z["crossed"][:, :, c, ix]
            mask = z["early"][:, :, c].all(1) & (cue.sum(1) == 1)
            if mask.sum() < 15:
                continue
            a = np.flatnonzero(mask)
            b = cue[a].argmax(1)
            ci = bootstrap(d, r[a])
            for label in ["first", "effective", "hurt"]:
                one = labels[label][a, b].astype(float)
                other = labels[label][a, 1 - b].astype(float)
                rows.append(
                    dict(
                        split="descriptive",
                        ref=phase,
                        scope=channel,
                        task=label,
                        n=len(a),
                        events=one.sum(),
                        hit=one.mean(),
                        control=other.mean(),
                        **ci(one - other),
                    )
                )
    for c, channel in enumerate(["step", "gun"]):
        for ix, phase in enumerate(["turn", "prior", "held"]):
            cue = z["same_event"][:, :, c, ix]
            a = np.flatnonzero(z["shared"][:, c] & (cue.sum(1) == 1))
            if len(a) < 15:
                continue
            b = cue[a].argmax(1)
            ci = bootstrap(d, r[a])
            aligned = labels["effective"] & (z["who"] == z["emitter"][:, :, c])
            for label, outcome in [
                ("first", labels["first"]),
                ("effective", labels["effective"]),
                ("shared_hit", aligned),
            ]:
                one = outcome[a, b].astype(float)
                other = outcome[a, 1 - b].astype(float)
                rows.append(
                    dict(
                        split="shared_event",
                        ref=phase,
                        scope=channel,
                        task=label,
                        n=len(a),
                        events=one.sum(),
                        hit=one.mean(),
                        control=other.mean(),
                        **ci(one - other),
                    )
                )
    for name in ["full", "counts", "wrong", "coarse"]:
        p = results["strict"][name][1][:, :, 0]
        clock = results["strict"]["full"][1][:, :, 0].max(1)
        for cut in [0.2, 0.3, 0.4]:
            a = first(r, z["tick"], clock, clock >= cut)
            winner = p[a].argmax(1)
            pred = p[a, winner]
            hit = labels["first"][a, winner]
            ref = labels["first"][a, results["strict"]["full"][1][a, :, 0].argmax(1)]
            rows.append(
                dict(
                    split="paired_call",
                    ref=name,
                    task="first",
                    n=len(a),
                    events=hit.sum(),
                    cut=cut,
                    pred=pred.mean(),
                    hit=hit.mean(),
                    **bootstrap(d, r[a])(ref.astype(float) - hit),
                )
            )


def calls(d, z, labels, results, rows):
    r = z["r"]
    for name in ("full", "counts", "wrong"):
        for j, (task, y) in enumerate(labels.items()):
            if task not in ("first", "half", "long", "effective"):
                continue
            p = results["strict"][name][1][:, :, j]
            score = p.max(1)
            arm = p.argmax(1)
            i = np.arange(len(r))
            correct = y[i, arm]
            for cut in [0.20, 0.30, 0.40] if task == "first" else [0.08, 0.12, 0.16]:
                a = first(r, z["tick"], score, score >= cut)
                if len(a) < 10:
                    continue
                h = a[correct[a]]
                miss = a[~correct[a]]
                m = arm[h]
                rows.append(
                    dict(
                        split="calls",
                        ref=name,
                        task=task,
                        cut=cut,
                        rounds=len(np.unique(r)),
                        n=len(a),
                        events=len(h),
                        hit=correct[a].mean(),
                        pred=score[a].mean(),
                        other=y[miss, 1 - arm[miss]].sum(),
                        slow=(z["clean"][h] >= 64).sum(),
                        lag=np.median(z["fire"][h, m]) / 64 if len(h) else np.nan,
                        effective=z["effective"][h, m].sum(),
                        source=(z["source"][h, m] & z["effective"][h, m]).sum(),
                        won=z["win"][h].sum(),
                        **bootstrap(d, r[a])(correct[a] - score[a]),
                    )
                )
                if name == "full" and ((task == "first" and cut == 0.30) or (task == "long" and cut == 0.12)):
                    comp = results["strict"]["counts"][1][i, arm, j]
                    for group in [h[(z["clean"][h] >= 64) & z["effective"][h, m]], h[z["effective"][h, m]], miss]:
                        if not len(group):
                            continue
                        u = group[(score - comp)[group].argmax()]
                        row = d.iloc[r[u]]
                        print(
                            task,
                            row.pair,
                            row["map"],
                            row["round"],
                            r[u],
                            z["tick"][u],
                            z["i"][u] + 1,
                            "pick",
                            z["i"][u, arm[u]] + 1,
                            round(score[u], 4),
                            round(comp[u], 4),
                            "fire",
                            z["fire"][u],
                            "lag",
                            z["lag"][u],
                            "effective",
                            z["effective"][u],
                            "source",
                            z["source"][u],
                            "win",
                            z["win"][u],
                            "cue",
                            z["activity"][u].astype(int).ravel(),
                            flush=True,
                        )


def main():
    d, z, forms, labels = dataset()
    print(len(z["r"]), flush=True)
    results, signed = fit(d, z, forms, labels)
    rows = []
    evaluate(d, z, labels, results, signed, rows)
    diagnostics(d, z, labels, results, signed, rows)
    calls(d, z, labels, results, rows)
    pd.DataFrame(rows).to_csv(OUT / "tanzaniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
