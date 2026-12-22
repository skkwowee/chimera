"""Tantalite. Will a quiet player answer a nearby teammate's shot?

Use each active preplant Aragonite clock two seconds after a wound.
Choose the injured side on that clock, even for fatal wounds. Keep each
survivor silent for 32 ticks with a living teammate within 750 units.
The nearest teammate is the possible starter. Both T and CT use the same
Smithsonite design by swapping T to the CT input layout. The model
never gets opposing positions or identity, only public counts plus
anonymous screen and sound estimates for the friendly pair. Sector
estimates follow Smithsonite and mask nearby friendly activity in
the same channel and bin. No actual perception or communication is known.

Primary binary Brier for delayed response on Fresh pairs, comparing
staged and direct fits to the same Full features. Fresh means neither
player fired a gun in the past half second. Volley means the nearest
teammate did. Start means the neighbor fired strictly before the quiet
player and by the two-second horizon. Delay additionally requires a
first shot by that player within one second of the starter's first shot
and within the same horizon. Events stop at round end. Surviving to
that endpoint with a delayed response defines Safe_reply. Damage requires
a delayed response and the responder dealing gun HP from the response
tick to the horizon. Same requires such damage to a rival exchanging
gun HP in either direction with the starter in the horizon. This check
uses spectator labels only. Both ignores order. Personal and Peer are
marginal firing events. There may be no connection between the shots.

Fit pooled ridge logistic regressions with training-fold scales and
Smithsonite inputs, side, friendly carrier flags and last-shot cadence.
Direct uses 28 accelerated steps and two intercept updates, plus one
Newton step on rare full and own outcomes. Compare to a converged solver
on the first strict Full split. Stage predicts Start, then response
given Start, then damage or survival given response. Multiply held
probabilities without held future inputs. Joint predicts neighbor fire,
then personal fire conditional on it, then ordered response given both.
Win predicts a friendly victory conditional on each of no start, start
alone, response without damage, and response with damage. Average with
predicted branch probabilities and across eligible pairs at the clock.

Controls reuse Smithsonite. Own excludes teammate anonymous audio
but keeps estimated sight. State drops both sound reports. Switch
reassigns a teammate report to another eligible listener if possible.
Mirror reverses its bearing. Prior moves it back 0.5 s. Gun and Step
keep just one teammate channel. No_screen removes both screens and
Still drops motion features. A response suffix substitutes only the
conditional response fit. Both controls and secondary targets are
exploratory. Strict excludes both teams, event and map. Teams allows
map and Maps excludes just map. Intervals resample fixed forecasts
by series. Repeated clocks overlap. First keeps all eligible pairs
on the earliest qualifying clock of each round within the named group.
Unique keeps one unordered pair per clock. Long_gap requires a full
second of silence for both players. Calls use the first crossing per
round and scope, highest score then lowest slot on ties. Lead and
complete are median times on hits to starter and response. Examples
print starter then responder, one-based slots, timing in ticks at 64 Hz.
Development only. No live advice or causal inference.
"""

import time
from itertools import pairwise

import numpy as np
import pandas as pd
from aragonitebank16 import window
from irokocue16 import logistic
from phosgeniteview16 import frame, observed
from scipy.special import expit, logit
from smithsoniteview16 import AGE, OUT, bootstrap, design, first, folds, labels, load, select

FILE = OUT / "tantaliteview.csv"


def orient(ds, z, ct):
    d, _, b, raw, fall = ds
    key = np.flatnonzero(z["j"] // 5 == ct)
    ix = z["ix"][key]
    np.testing.assert_array_equal(z["j"][key], b["j"][ix])
    if not ct:
        raw = raw.copy()
        slots = raw[:, 2:4]
        slots[slots >= 0] = (slots[slots >= 0] + 5) % 10
        b = {**b, "j": (b["j"] + 5) % 10, "x": np.roll(b["x"], 5, axis=2)}
        fall = np.roll(fall, 5, axis=1)
    assert (b["j"][ix] >= 5).all()
    mine = slice(5 * ct, 5 * ct + 5)
    foe = slice(5 - 5 * ct, 10 - 5 * ct)
    live = z["live"][key, mine]
    last = z["activity"][key, mine, 0]
    now = z["tick"][key]
    r = z["r"][key]
    np.testing.assert_array_equal(live, fall[r, 5:] > now[:, None])
    np.testing.assert_array_equal(now, b["tick"][ix] + AGE)
    np.testing.assert_array_equal(b["x"][ix, np.searchsorted(b["off"], 128), 5:], z["x"][key, 0, mine])
    screens = []
    for age in (0, 1):
        current = z["x"][key, age]
        on = z["seen"][key, age] & frame(current, current[:, :, 10] > 0)[1] & (current[:, :, 14, None] <= 0)
        screens.append(on[:, mine, foe].any(2))
    q = dict(
        r=r,
        ids=ix,
        tick=now - AGE,
        valid=live,
        sec=z["sec"][key],
        kit=z["kit"][key, mine],
        n_t=z["live"][key, foe].sum(1),
        last=last,
        counter=z["counter"][key, mine],
        near=np.exp(-z["dist"][key, 0, :, mine].min(1) / 750),
        screen=np.stack(screens, 2),
    )
    q["u"], q["slot"] = np.where(live & (last >= 32))
    t = select(b, q)
    data = d, None, b, raw, fall
    forms = design(data, q, t)
    u, i, j = t["u"], t["i"], t["j"]
    t.update(
        side=np.full(len(u), ct),
        self_view=q["screen"][u, i].any(1),
        both_silent=(last[u, i] >= 64) & (last[u, j] >= 64),
    )
    recency = last[u, j]
    t["recent"] = recency
    cadence = np.c_[
        recency < 4,
        recency < 12,
        recency < 24,
        np.exp(-recency / 16),
        last[u, i] < 48,
        q["kit"][u, i, 0],
        q["kit"][u, j, 0],
        t["side"],
    ]
    x = {k: np.c_[v, cadence] for k, v in forms.items() if k != "count"}
    y = labels(data, q, t)
    y["win"] = y["win"] if ct else ~y["win"]
    tick = t["tick"]
    a, e = window(raw, t["r"], tick, 128)
    _, when, src, dst, gun, kind, hp = e.T
    gap = when - tick[a]
    hurt = (gun == 1) & (kind == 0) & (hp > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    contact = np.zeros((len(u), 5), bool)
    attack = src == j[a] + 5
    defend = dst == j[a] + 5
    h = hurt & (attack | defend)
    contact[a[h], np.where(attack[h], dst[h], src[h])] = True
    m = hurt & (src == i[a] + 5) & (gap >= t["mine"][a])
    hit = np.full(len(u), 999)
    np.minimum.at(hit, a[m], gap[m])
    shared = np.zeros(len(u), bool)
    shared[a[m][contact[a[m], dst[m]]]] = True
    assert (y["common"][shared]).all()
    lead = (t["theirs"] < t["mine"]) & y["peer"]
    response = y["delay"]
    assert not (response & ~lead).any()
    y.update(
        start=lead,
        damage=response & (hit <= 128),
        safe_reply=response & ~y["loss"],
        same=response & shared,
        win_damage=response & (hit <= 128) & y["win"],
    )
    t.update(hp_tick=hit, u=key[u])
    return t, x, y


def prepare():
    ds = load()
    z = observed()
    assert len(z["r"]) == 13169
    chunks = [orient(ds, z, c) for c in (0, 1)]
    t, x, y = [{k: np.concatenate([left[k], right[k]]) for k in left} for left, right in zip(*chunks, strict=True)]
    assert all(np.isfinite(mat).all() for mat in x.values())
    print("pairs clocks rounds", len(t["r"]), len(np.unique(t["u"])), len(np.unique(t["r"])))
    for name, s in dict(volley=t["active"], fresh=~t["active"]).items():
        print(name, s.sum(), {k: int(v[s].sum()) for k, v in y.items()})
    return ds[0], t, x, y


CORE = ("start", "personal", "delay", "peer", "both")
EXTRA = ("safe_reply", "damage", "win", "loss")


def logits(x, y, steps=28):
    """Parallel ridge-logistic fits. Shared curvature upper bound with Nesterov acceleration."""
    penalty = 300.0
    width = x.shape[1]
    beta = np.zeros((width, y.shape[1]))
    beta[0] = logit(y.mean(0).clip(0.001, 0.999))
    ridge = np.eye(width) * penalty
    ridge[0, 0] = 0
    inverse = np.linalg.inv(0.25 * (x.T @ x) + ridge)
    prev = beta.copy()
    for it in range(steps):
        estimate = beta + (it / (it + 3)) * (beta - prev)
        prev = beta
        fitted = expit(x @ estimate)
        gradient = x.T @ (fitted - y) + penalty * estimate
        gradient[0] -= penalty * estimate[0]
        beta = estimate - inverse @ gradient
    # Intercept refresh avoids lingering offsets on low prevalence labels.
    for _ in range(2):
        fitted = expit(x @ beta)
        beta[0] -= (fitted - y).sum(0) / (fitted * (1 - fitted)).sum(0).clip(1)
    # One Newton step for sparse events, whose intercepts converge slowly.
    if y.shape[1] > 4:
        for col in range(y.shape[1]):
            if y[:, col].mean() > 0.1:
                continue
            z = expit(x @ beta[:, col])
            grad = x.T @ (z - y[:, col]) + ridge @ beta[:, col]
            h = x.T @ ((z * (1 - z))[:, None] * x) + ridge
            beta[:, col] -= np.linalg.solve(h, grad)
    return beta


def cross(d, t, x, y):
    group, panel = folds(d, t["r"])
    begin = time.monotonic()
    result = {s: {} for s in panel}
    for mode, z in x.items():
        extended = mode in ("own", "full")
        labels = list(CORE + EXTRA if extended else ("start", "delay"))
        truth = np.column_stack([y[k] for k in labels]).astype(float)
        coding = np.c_[4 * y["start"], 4 * y["delay"], 4 * y["damage"]]
        for s, parts in panel.items():
            if not extended and s != "strict":
                continue
            guesses = {}
            for f, (a, b) in enumerate(parts):
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()
                train = z[tr]
                mu = train.mean(0)
                sd = train.std(0).clip(0.05)

                def scale(data, mu=mu, sd=sd):
                    return np.c_[np.ones(len(data)), ((data - mu) / sd).clip(-5, 5)]

                v, w = scale(train), scale(z[te])

                def save(k, p, te=te, guesses=guesses, z=z):
                    guesses.setdefault(k, np.full(len(z), np.nan))[te] = p

                def conditional(mask, target, v=v, w=w, tr=tr):
                    return expit(w @ logistic(v[mask[tr]], target[tr][mask[tr]], penalty=150))

                fits = logits(v, truth[tr])
                if f == 0 and s == "strict" and mode == "full":
                    errors = []
                    for col, _key in enumerate(labels):
                        ref = logistic(v, truth[tr, col], penalty=300)
                        errors.append(abs(expit(w @ ref) - expit(w @ fits[:, col])).max())
                    print("first split max abs differences to converged fits", list(zip(labels, errors, strict=True)))
                direct = dict(zip(labels, expit(w @ fits).T, strict=True))
                for key, p in direct.items():
                    save(key, p)
                starter = direct["start"]
                follow = conditional(y["start"], y["delay"])
                reply = starter * follow
                save("follow", follow)
                save("stage_delay", reply)
                if not extended:
                    continue
                safe = conditional(y["delay"], y["safe_reply"])
                damage = conditional(y["delay"], y["damage"])
                save("stage_safe_reply", reply * safe)
                save("stage_damage", reply * damage)
                joint = direct["peer"] * conditional(y["peer"], y["personal"])
                save("stage_both", joint)
                save("joint_delay", joint * conditional(y["both"], y["delay"]))
                # Marginalize the mutually exclusive reply branches at test.
                dist = np.c_[1 - starter, starter - reply, reply * (1 - damage), reply * damage]
                np.testing.assert_allclose(dist.sum(1), 1, atol=1e-10)
                states = 4 * np.tri(4, 3, -1)
                beta = logistic(np.c_[v, coding[tr, :3]], y["win"][tr], penalty=300)
                chance = expit((w @ beta[:-3])[:, None] + states @ beta[-3:])
                save("stage_win", (dist * chance).sum(1))
            assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in guesses.values())
            print(
                mode,
                s,
                round(time.monotonic() - begin, 2),
                [(k, round(float(((guesses[k] - y["delay"]) ** 2).mean()), 7)) for k in ("delay", "stage_delay")],
                flush=True,
            )
            result[s][mode] = guesses
    return result


def groups(t):
    u = t["u"]
    pair = 25 * u + 5 * np.minimum(t["i"], t["j"]) + np.maximum(t["i"], t["j"])
    unique = np.zeros(len(u), bool)
    unique[np.unique(pair, return_index=True)[1]] = True
    fresh = ~t["active"]
    ct = t["side"] == 1

    def early(mask):
        e = first(t["r"], t["tick"], np.zeros(len(u)), mask)
        return mask & np.isin(u, u[e])

    return dict(
        all=u >= 0,
        fresh=fresh,
        volley=~fresh,
        first=early(u >= 0),
        first_fresh=early(fresh),
        first_volley=early(~fresh),
        unique_fresh=fresh & unique,
        t_fresh=fresh & ~ct,
        ct_fresh=fresh & ct,
        t_volley=~fresh & ~ct,
        ct_volley=~fresh & ct,
        long_gap=t["both_silent"],
        fresh_step=fresh & t["step"],
        fresh_gun=fresh & t["gun"],
        fresh_hidden=fresh & ~t["sight"] & ~t["self_view"],
        fresh_other=fresh & (t["j"] != t["wrong"]),
    )


def evaluate(d, t, y, results, rows):
    r = t["r"]
    for name, mask in groups(t).items():
        big = name in ("all", "fresh", "volley", "first_fresh")
        ci = bootstrap(d, r[mask])
        detail = {"strict", "teams", "maps"} if big else {"strict"}
        for split, p in results.items():
            if split not in detail:
                continue
            full, own = p["full"], p["own"]

            def compare(target, k, a, ref, b, *, scope=name, s=split, m=mask, interval=ci):
                truth = y[target][m]
                one = (a[m] - truth) ** 2
                two = (b[m] - truth) ** 2
                rows.append(
                    dict(
                        kind="brier",
                        scope=scope,
                        split=s,
                        target=target,
                        model=k,
                        ref=ref,
                        n=len(truth),
                        hits=truth.sum(),
                        pred=a[m].mean(),
                        observed=truth.mean(),
                        score=one.mean(),
                        base=two.mean(),
                        **interval(two - one),
                    )
                )

            for target in ("delay", "safe_reply", "damage", "both"):
                stage = full["stage_" + target]
                compare(target, "stage", stage, "direct", full[target])
                if big:
                    compare(target, "stage", stage, "own_stage", own["stage_" + target])
            compare("delay", "stage", full["stage_delay"], "joint", full["joint_delay"])
            for target in ("start", "personal", "peer"):
                compare(target, "full", full[target], "own", own[target])
            if name in ("fresh", "volley", "long_gap", "fresh_other") and split == "strict":
                for k, q in p.items():
                    if k == "full":
                        continue
                    if k != "own":
                        compare("start", "full", full["start"], k, q["start"])
                    if k != "own" or not big:
                        compare("delay", "stage", full["stage_delay"], k + "_stage", q["stage_delay"])
                    compare("delay", "stage", full["stage_delay"], k + "_response", full["start"] * q["follow"])
            if big:
                # Average a team's forecasts across qualifying pairs on this clock.
                _, ix, g = np.unique(t["u"][mask], return_index=True, return_inverse=True)
                count = np.bincount(g)
                cuts = np.flatnonzero(mask)[ix]
                assert (t["side"][cuts][g] == t["side"][mask]).all()

                def avg(v, g=g, mask=mask, count=count):
                    return np.bincount(g, v[mask]) / count

                diff = bootstrap(d, r[cuts])
                truth = y["win"][cuts]
                for key, ref, b in (
                    ("stage", "direct", full["win"]),
                    ("stage", "own", own["win"]),
                    ("direct", "own", own["win"]),
                ):
                    a = full["stage_win"] if key == "stage" else full["win"]
                    score = (avg(a) - truth) ** 2
                    base = (avg(b) - truth) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            scope=name,
                            split=split,
                            target="win",
                            model=key,
                            ref=ref,
                            n=len(ix),
                            hits=truth.sum(),
                            pred=avg(a).mean(),
                            observed=truth.mean(),
                            score=score.mean(),
                            base=base.mean(),
                            **diff(base - score),
                        )
                    )
        if name in ("all", "fresh", "volley", "long_gap", "t_fresh", "ct_fresh"):
            for group, m in dict(
                all=mask,
                step=mask & t["step"],
                gun_only=mask & t["gun"] & ~t["step"],
                neither=mask & ~t["nearby"],
                screen=mask & t["sight"],
            ).items():
                rows.append(
                    dict(
                        kind="rates",
                        scope=name,
                        split="strict",
                        model=group,
                        n=m.sum(),
                        **{k: a[m].sum() for k, a in y.items()},
                    )
                )


def alerts(d, t, y, p, rows):
    for name in ("fresh", "volley"):
        mask = groups(t)[name]
        n = len(np.unique(t["r"][mask]))
        for key, cuts in (
            ("delay", (0.05, 0.10, 0.15, 0.20, 0.30)),
            ("damage", (0.05, 0.10, 0.15)),
            ("safe_reply", (0.1, 0.2)),
        ):
            pred = p["stage_" + key]
            bounds = (0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.01)
            for lo, hi in pairwise(bounds):
                m = mask & (pred >= lo) & (pred < hi)
                if m.any():
                    rows.append(
                        dict(
                            kind="calibration",
                            scope=name,
                            split="strict",
                            target=key,
                            model="stage",
                            cut=lo,
                            n=m.sum(),
                            hits=y[key][m].sum(),
                            pred=pred[m].mean(),
                            observed=y[key][m].mean(),
                        )
                    )
            for cut in cuts:
                idx = first(t["r"], t["tick"], pred, mask & (pred >= cut))
                if not len(idx):
                    continue
                hits = idx[y[key][idx]]
                lead = t["theirs"][hits] / 64
                follow = t["mine"][hits] / 64
                rows.append(
                    dict(
                        kind="call",
                        scope=name,
                        split="strict",
                        target=key,
                        model="stage",
                        cut=cut,
                        n=len(idx),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        rounds=n,
                        pred=pred[idx].mean(),
                        observed=len(hits) / len(idx),
                        lead=np.median(lead) if len(hits) else np.nan,
                        complete=np.median(follow) if len(hits) else np.nan,
                        half=(lead >= 0.5).sum(),
                        one=(lead >= 1).sum(),
                        safe_reply=y["safe_reply"][hits].sum(),
                        damage=y["damage"][hits].sum(),
                        shared=y["same"][hits].sum(),
                        won=y["win"][hits].sum(),
                    )
                )
                if key != "delay" or cut != 0.10:
                    continue
                for ct in (0, 1):
                    side = idx[t["side"][idx] == ct]
                    for opt in (y["same"], y["damage"] & ~y["same"], y["start"] & ~y["delay"], ~y["peer"]):
                        sub = side[opt[side]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(t["theirs"][sub])] if y["delay"][sub[0]] else sub[np.argmax(pred[sub])]
                        desc = d.iloc[t["r"][a]]
                        body = {
                            k: int(t[k][a])
                            for k in (
                                "recent",
                                "step",
                                "gun",
                                "sight",
                                "self_view",
                                "theirs",
                                "mine",
                                "hp_tick",
                                "loss",
                            )
                        }
                        print(
                            "example",
                            name,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if ct else "T",
                            t["j"][a] + 1,
                            t["i"][a] + 1,
                            round(float(pred[a]), 3),
                            body,
                            "shared",
                            y["same"][a],
                            "won",
                            y["win"][a],
                            flush=True,
                        )


def main():
    d, t, x, y = prepare()
    results = cross(d, t, x, y)
    rows = []
    evaluate(d, t, y, results, rows)
    alerts(d, t, y, results["strict"]["full"], rows)
    df = pd.DataFrame(rows)
    df.to_csv(FILE, index=False, float_format="%.9f")
    print(
        df.query("split=='strict' and scope in ('fresh','volley') and ref in ('direct','own')")[
            ["scope", "target", "model", "ref", "n", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
