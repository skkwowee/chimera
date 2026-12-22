"""Benitoite. Can a teammate's response help predict a delayed safe counter?

Use all Tanzanite development pairs from the friendly side. At 0.5s
after a gun death neither member has fired or exchanged opposing
firearm HP since the death, and neither has an estimated enemy screen
at the death or pause. Use 8Hz actor and paired ally motion, estimated
anonymous reports and friendly telemetry. No unseen opponents' poses or
source IDs as features. Reports do not demonstrate actual perception.

Forecast the first of the pair with a unique opposing gun damage
exchange over the next 4s. Require at least one full second before
either shoots or exchanges gun HP. Same-tick pair involvements, multiple
opponents at the first tick, early shots and no contact score as none.
Safe (primary) means that first actor deals before taking and stays
alive for 1s after the hit or to round end. Supported means an ally
damages that rival in the following second. Punished means first takes
damage without any allied gun-damage reply to the same enemy within
one second, excluding the listener's own answer. Trade requires that
actor killed on the first tick and an ally kills the killer strictly
later within 1s. Pair follows the same rule as supported, specific ally.
Opposing identities and future states are used for labels only.

Use Brookite factorization: clear the lead gate, encounter, role, then
conversion. Only training outcomes restrict conditional fits. Forecast
all clocks, never select by future action. Compare incremental reaction
and support versus motion + unsigned counts and facing. Anonymous cue
direction from relative source at emission, aligned to each listener.
Turn from 16 to 32 ticks toward a report from ticks 1..16 or previously
holding. Pair agreement and ally cover modeled with each aiming at
a static hypothetical point 700u ahead. No checks that point exists or
is occupied. Wrong changes reaction assignment only. Older uses a turn
from before the kill, keeping actual bearings through pause. Later
reports overlap movement and are not evidence of intentional response.
Strict holds out teams, event, map. Joint Brier sums both named actors
and none. Series bootstrap holds fits fixed. Overlapping clocks. Calls
first per round. Positive gains favor named model, except calibration
reports observed minus predicted. This is a replay study.

Exploratory regularization: hold bearing-model lead, encounter and
actor probabilities fixed. Predict conversion with just the learned
training mean (flat), friendly loadout and player status (gear), or
add anonymous reports, reaction features or assigned ally loadout.
Gear uses current HP, armor, equipment value, clip, reload, scope and
flash proxies. Flip interchanges loadout assignment only. Compact
score rows use gear as the candidate versus each named control.
Additional casualty trade label allows the same rival to kill the
actor by +64 after initial contact, and a different ally to gun-kill
that rival strictly within 64 ticks after death. Death horizon stops
at round end. This retrospective outcome need not be a one-hit kill.
Pair_direct uses both actors' bearing features through sum and contrast
on the same targets with no gate or contact conditioning. Bare uses
side, roster, clock and estimated friendly sight. Armor adds equipment,
HP adds health only. No_hp omits HP while retaining other gear.
Fixed rows lock the reaction model's role and exposure forecast.
Mixed requires both teammates receive at least one potential report.
Observed rows compare exactly one late turner to the other when
both have an early cue in that channel, irrespective of source.
"""

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from tanzaniteview16 import dataset
from varisciteview16 import ridge


def examples(z):
    t, ev = load()
    grid = tracks(t)
    r = z["r"]
    n = len(r)
    root = {(r, c): j for j, (r, c) in enumerate(zip(t["r"], t["tick"], strict=True))}
    key = np.array([root[p] for p in zip(r, z["tick"] - 32, strict=True)])
    x = grid[key[:, None, None], np.array([1, 3, 5, 7])[None, :, None], z["i"][:, None, :]]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    shock = np.full(n, 999)
    hit = np.full(n, 999)
    rival = np.full(n, -1)
    reply = np.full(n, 999)
    labels = {
        name: np.zeros((n, 2), bool)
        for name in ("contact", "safe", "supported", "punished", "trade", "pair", "fall", "casualty")
    }
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, clock, s, v, gun, kind, hp = ev[a:b].T
        dt = clock - z["tick"][j]
        post = (dt > 0) & (dt <= 256)
        hurt = (kind == 0) & (hp > 0) & (gun == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        member = (s == z["i"][j, 0]) | (s == z["i"][j, 1])
        receiver = (v == z["i"][j, 0]) | (v == z["i"][j, 1])
        fire = post & (kind == 2) & (gun == 1) & member
        contact = post & hurt & (member | receiver)
        hit[j] = dt[contact].min(initial=999)
        shock[j] = min(hit[j], dt[fire].min(initial=999))
        if shock[j] < 64 or hit[j] > 256:
            continue
        at = contact & (dt == hit[j])
        who = np.unique(np.where(member[at], s[at], v[at]))
        other = np.unique(np.where(member[at], v[at], s[at]))
        if len(who) != 1 or len(other) != 1 or member[at].all() != member[at].any():
            continue
        p = who[0]
        k = other[0]
        u = int(z["i"][j, 1] == p)
        rival[j] = k
        follow = (dt > hit[j]) & (dt <= hit[j] + 64)
        friend = (s != p) & (s // 5 == p // 5) & (s >= 0)
        returned = follow & friend & hurt & (v == k)
        reply[j] = dt[returned].min(initial=999)
        killed = (kind == 1) & (v == p) & (dt >= hit[j]) & (dt <= hit[j] + 64)
        deal = member[at].all()
        labels["contact"][j, u] = True
        labels["safe"][j, u] = deal and not killed.any()
        labels["supported"][j, u] = returned.any()
        labels["punished"][j, u] = not deal and not returned.any()
        labels["pair"][j, u] = (returned & (s == z["i"][j, 1 - u])).any()
        labels["fall"][j, u] = killed.any()
        exact = dt[killed & (s == k) & (gun == 1)].min(initial=999)
        labels["casualty"][j, u] = (exact < 999) and (
            friend & (dt > exact) & (dt <= exact + 64) & (v == k) & (kind == 1) & (gun == 1)
        ).any()
        labels["trade"][j, u] = (killed & (dt == hit[j]) & (s == k) & (gun == 1)).any() and (
            follow & friend & (v == k) & (kind == 1) & (gun == 1)
        ).any()
    np.testing.assert_array_equal(shock < 64, z["clean"] < 64)
    z.update(shock=shock, hit=hit, rival=rival, reply=reply)
    return x, labels


def align(x, friend):
    yaw = np.deg2rad(x[:, :, 3])
    fwd = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    aim = x[:, :, :2] + 700 * fwd
    vector = aim - friend[:, :, :2]
    dist = norm(vector)
    unit = vector / dist.clip(min=1)[:, :, None]
    dy = np.deg2rad(friend[:, :, 3])
    match = np.arccos((unit[:, :, 0] * np.cos(dy) + unit[:, :, 1] * np.sin(dy)).clip(-1, 1))
    gap = norm(x[:, :, :3] - friend[:, :, :3])
    strength = np.exp(-match / 0.4 - dist / 1500)
    return np.stack([strength, (match < 0.35) & (dist <= 1500), np.exp(-gap / 500), np.cos(yaw - dy)], 2)


def design(z, x, f):
    n = len(x)
    actor = x.transpose(0, 2, 1, 3).reshape(n * 2, 4, -1)
    peer = x[:, :, ::-1].transpose(0, 2, 1, 3).reshape(n * 2, 4, -1)
    co = align(actor, peer).reshape(n, 2, 4, 4)
    change = z["crossed"].astype(float)

    def combine(*items):
        return np.concatenate([m.reshape(n, 2, -1) for m in items], axis=2)

    state = combine(f["counts"], co[:, :, 1], co[:, :, 3])
    # Direction-only control: early and late error at start and now.
    count = f["counts"].shape[2]
    direct = f["static"][:, :, count:]
    base = combine(state, direct)

    def response(c, old, ref, shared):
        focus = c[:, :, :, ref]
        held = c[:, :, :, 2]
        mate = focus[:, ::-1]
        recent = co[:, :, 3, :2] - co[:, :, old, :2]
        proj = co[:, :, 3, 0, None]
        return combine(
            focus, held, focus * mate, focus * held[:, ::-1], focus * proj, mate * proj, recent, shared * mate
        )

    actual = response(change, 2, 0, z["early"])
    previous = response(change, 0, 1, z["early"])
    info = actor[:, 3]
    status = combine(
        info[:, 5] / 100,
        info[:, 6] / 100,
        info[:, 7] / 5000,
        info[:, 8].clip(0, 30) / 30,
        info[:, 8] <= 0,
        info[:, 9:11],
        info[:, 14] > 0,
    )
    # First 7 state fields are intercept, side, killer-side flag,
    # elapsed seconds, live and teammate counts and friendly sight.
    basic = f["counts"][:, :, :7]
    gear = combine(basic, status)
    z["small"] = dict(
        flat=basic[:, :, :1],
        bare=basic,
        hp=combine(basic, status[:, :, :1]),
        no_hp=combine(basic, status[:, :, 1:]),
        armor=combine(basic, status[:, :, 1:3]),
        gear=gear,
        flip=combine(basic, status[:, ::-1]),
        both=combine(gear, status[:, ::-1]),
        gear_cue=combine(gear, direct),
        gear_action=combine(gear, direct, actual),
    )
    return dict(
        unsigned=state,
        bearing=base,
        reaction=combine(base, actual),
        lag=combine(base, previous),
        swapped=combine(base, response(change[:, ::-1], 2, 0, z["early"])),
        no_pair=f["static"],
        minimal=f["counts"],
    )


def refits(d, z, y, forms):
    r = z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[ix]]
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    signed = y["contact"][:, 0].astype(float) - y["contact"][:, 1].astype(float)
    quiet = z["shock"] >= 64
    joined = signed != 0
    outcomes = np.stack(list(y.values()), axis=2).astype(float)
    predictions = {s: {} for s in folds}
    pieces = {s: {} for s in folds}
    chances = {s: {} for s in folds}
    for key, x in forms.items():
        period = ridge(x.mean(1), quiet[:, None], r >= 0, g, folds, 100, True)
        risk = ridge(x.mean(1), joined[:, None], quiet, g, folds, 100, True)
        first_actor = ridge(x[:, 0] - x[:, 1], signed[:, None], joined, g, folds, 90, False)
        convert = ridge(
            x.reshape(len(r) * 2, -1),
            outcomes.reshape(len(r) * 2, -1),
            y["contact"].ravel(),
            np.repeat(g, 2),
            folds,
            80,
            True,
        )
        if key in ("bearing", "reaction"):
            linear = ridge(
                x.reshape(len(r) * 2, -1),
                outcomes.reshape(len(r) * 2, -1),
                np.repeat(r >= 0, 2),
                np.repeat(g, 2),
                folds,
                100,
                True,
            )
        for split in folds:
            # Evaluate each possible actor, including on rows where they did not act.
            a = period[split].clip(0, 1)
            b = risk[split].clip(0, 1)
            role1 = first_actor[split].clip(-1, 1)
            p = a * b * np.column_stack([1 + role1, 1 - role1]) / 2
            pieces[split][key] = p
            c = convert[split].reshape(len(r), 2, -1).clip(0, 1)
            c[:, :, 0] = 1
            chances[split][key] = c
            predictions[split][key] = p[:, :, None] * c
            if key in ("bearing", "reaction"):
                raw = linear[split].reshape(len(r), 2, -1).clip(0, 1)
                predictions[split]["direct_" + key] = raw / raw.sum(1, keepdims=True).clip(min=1)
    pair = forms["bearing"]
    average = ridge(pair.mean(1), outcomes.sum(1), r >= 0, g, folds, 100, True)
    contrast = ridge(pair[:, 0] - pair[:, 1], outcomes[:, 0] - outcomes[:, 1], r >= 0, g, folds, 90, False)
    for split, models in predictions.items():
        u = average[split].clip(0, 1)
        v = contrast[split].clip(-1, 1)
        raw = np.stack([u + v, u - v], axis=1).clip(0, 2) / 2
        models["pair_direct"] = raw / raw.sum(1, keepdims=True).clip(min=1)
        models["fixed_bearing"] = pieces[split]["reaction"][:, :, None] * chances[split]["bearing"]
        models["fixed_unsigned"] = pieces[split]["reaction"][:, :, None] * chances[split]["unsigned"]
    for key, x in z["small"].items():
        convert = ridge(
            x.reshape(2 * len(r), -1),
            outcomes.reshape(2 * len(r), -1),
            y["contact"].ravel(),
            np.repeat(g, 2),
            folds,
            40,
            True,
        )
        for split, models in predictions.items():
            c = convert[split].reshape(len(r), 2, -1).clip(0, 1)
            c[:, :, 0] = 1
            models[key] = pieces[split]["bearing"][:, :, None] * c
    return predictions


def summary(d, z, y, results, rows):
    r = z["r"]
    scopes = dict(
        all=r >= 0,
        loss=~z["same"],
        mixed=z["both"],
        steps=z["activity"][:, :, 0].any(1),
        gun=z["activity"][:, :, 1].any(1),
        no_team=~z["team"],
    )
    for name, keep in scopes.items():
        ci = bootstrap(d, r[keep])
        for split, models in results.items():
            if name != "all" and split != "strict":
                continue
            for j, (label, obs) in enumerate(y.items()):
                if name != "all" and label not in ("contact", "safe"):
                    continue

                def loss(p, keep=keep, obs=obs, j=j):
                    err = p[keep, :, j] - obs[keep]
                    return (err**2).sum(1) + err.sum(1) ** 2

                for ref, p in models.items():
                    if (
                        ref in z["small"]
                        or ref == "reaction"
                        or (
                            (name != "all" or label != "safe")
                            and ref not in ("unsigned", "bearing", "direct_reaction", "fixed_unsigned")
                        )
                    ):
                        continue
                    a = loss(models["reaction"])
                    b = loss(p)
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            task=label,
                            ref=ref,
                            n=len(a),
                            events=obs[keep].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )
    ci = bootstrap(d, r)
    for split, models in results.items():
        for j, (label, truth) in enumerate(y.items()):
            if label not in ("safe", "punished", "supported", "fall"):
                continue

            def error(key, models=models, j=j, truth=truth):
                delta = models[key][:, :, j] - truth
                return (delta**2).sum(1) + delta.sum(1) ** 2

            for ref in [
                "bearing",
                "reaction",
                "direct_bearing",
                "pair_direct",
                "hp",
                "no_hp",
                "bare",
                "armor",
                "flat",
                "flip",
                "both",
                "gear_action",
                "gear_cue",
            ]:
                if split != "strict" and label != "safe":
                    continue
                a = error("gear")
                b = error(ref)
                rows.append(
                    dict(
                        split=split,
                        scope="compact",
                        task=label,
                        ref=ref,
                        n=len(a),
                        events=truth.sum(),
                        brier=a.mean(),
                        base=b.mean(),
                        **ci(b - a),
                    )
                )
    for cue, chan in enumerate(["step", "gun"]):
        for k, state in enumerate(["turn", "prior", "held"]):
            active = z["crossed"][:, :, cue, k]
            mask = (active.sum(1) == 1) & z["early"][:, :, cue].all(1)
            a = np.flatnonzero(mask)
            arm = active[a].argmax(1)
            ci = bootstrap(d, r[a])
            for task in ("contact", "safe", "punished", "supported"):
                yes = y[task][a, arm].astype(float)
                no = y[task][a, 1 - arm].astype(float)
                rows.append(
                    dict(
                        split="observed",
                        scope=chan,
                        task=task,
                        ref=state,
                        n=len(a),
                        events=yes.sum(),
                        rate=yes.mean(),
                        other=no.mean(),
                        **ci(yes - no),
                    )
                )


def alerts(d, z, y, models, rows):
    r = z["r"]
    ix = np.arange(len(r))
    for key in ["reaction", "bearing", "unsigned", "direct_reaction", "gear"]:
        for j, label in enumerate(y):
            if label not in ("safe", "punished", "supported", "trade", "casualty"):
                continue
            p = models[key][:, :, j]
            actor = p.argmax(1)
            score = p.max(1)
            hit = y[label][ix, actor]
            for cut in [0.05, 0.075, 0.10] if label in ("safe", "punished") else [0.005, 0.01, 0.025]:
                a = first(r, z["tick"], score, score >= cut)
                if len(a) < 12:
                    continue
                h = a[hit[a]]
                miss = a[~hit[a]]
                rows.append(
                    dict(
                        split="calls",
                        scope=key,
                        task=label,
                        cut=cut,
                        n=len(a),
                        rounds=len(np.unique(r)),
                        events=len(h),
                        rate=hit[a].mean(),
                        pred=score[a].mean(),
                        premature=(z["shock"][miss] < 64).sum(),
                        other=y[label][miss, 1 - actor[miss]].sum(),
                        lag=np.median(z["hit"][h]) / 64 if len(h) else np.nan,
                        quiet=np.median(z["shock"][h]) / 64 if len(h) else np.nan,
                        wins=z["win"][h].sum(),
                        **bootstrap(d, r[a])(hit[a] - score[a]),
                    )
                )
                if key in ("reaction", "gear") and (
                    (cut == 0.1 and label == "safe")
                    or (cut == 0.005 and label == "casualty")
                    or (cut == 0.025 and label == "supported")
                ):
                    comp = models["bearing"][ix, actor, j]
                    for group in [h, miss]:
                        if not len(group):
                            continue
                        u = group[(score - comp)[group].argmax()]
                        g = d.iloc[r[u]]
                        print(
                            key,
                            label,
                            g.pair,
                            g["map"],
                            g["round"],
                            r[u],
                            z["tick"][u],
                            z["i"][u] + 1,
                            "pick",
                            z["i"][u, actor[u]] + 1,
                            round(score[u], 5),
                            round(comp[u], 5),
                            "hit",
                            hit[u],
                            "shock",
                            z["shock"][u],
                            "lag",
                            z["hit"][u],
                            "rival",
                            z["rival"][u] + 1,
                            "reply",
                            z["reply"][u],
                            "win",
                            z["win"][u],
                            flush=True,
                        )


def main():
    d, z, f, _ = dataset()
    x, y = examples(z)
    print({k: int(v.sum()) for k, v in y.items()}, flush=True)
    forms = design(z, x, f)
    results = refits(d, z, y, forms)
    rows = []
    summary(d, z, y, results, rows)
    alerts(d, z, y, results["strict"], rows)
    pd.DataFrame(rows).to_csv(OUT / "benitoiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
