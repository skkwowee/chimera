"""Player replay after losing a teammate. Development, no live advice.

Cedar's first strictly later grid pause after a gun death (1..8 ticks),
living killer by public record and surviving helpers. The focus group
'blind' had no sight estimate at -16,-8,0 and no personal shot -23..0.
No filtering by later events. Friendly telemetry including last sight
of fallen ally assumed shared. Opposing identities are retrospective
labels only. Nominal visibility checks map walls, view angle, scope,
smoke and flash. Anonymous in-range player_sound steps and gun events
use 1100 and 2000 units in bins without friendly sources. Neither sight
nor sound confirms perception. No inferred intent or causal claims.

Outcomes stop at death+128 ticks, delays measured from pause, 999 absent.
Trade requires killing the killer by gun and surviving that tick. Failed
means fired, died strictly later without trade. Help means damaging killer
and surviving. Contact means firearm HP exchanged with anyone. Warning
requires first contact after 32 ticks and no shot in first 16 ticks.
A gunshot may be unrelated. Alive through end of round counts as survival.

Direct multi-output ridge holds out teams, event and map. Models extend
Cedar's forward projections with competing helpers' reach and shooters,
then anonymously estimated acoustic activity. Controls shift movement,
sounds by listener or time, or hold pooled counts fixed. Positive gain
for score favors model. Alert is first crossing per round, breaking ties
by highest score, A hits B forecast, lead median seconds on hits. Series
intervals condition on fixed fitted probabilities. Associations exploratory.

Linked narrows failed to firearm HP exchange between helper and original
killer. It cannot verify target choice on any specific bullet. Success
requires a trade and survival. Firing is predicted independently of each
conditional branch. Factor multiplies the held firing estimate by each
branch probability trained on shooters in the training split. Fixed
controls replace branch only. Action controls replace firing only. Kit
uses roster, economy, spacing, equipment and own recent activity. Pool
holds squad sound totals. Wrong sound cycles to next living teammate,
self if alone. Latest and stale use bins 0 and 2 before the pause. P
includes personal cue history over three bins. No post-kill samples
beyond decision enter forecasts. Firing scope is a retrospective check
among blind helpers firing later. Joint scores three mutually exclusive
paths, surviving trade, fired then died without trading and other. Signed
uses first minus second path. First picks highest predicted firing
at first eligible blind pause in round.

Profiles take first blind firing alerts >= .40 and split by predicted
success minus failure conditional on shooting (low <= -.10, high >= .10).
Paired reports high minus low after greedy matching within series, map,
side and readiness on baseline, health, range and firing estimate. Error
is angle toward fallen ally's last estimated contact or gaze marker.
Outcome residuals use P win forecasts. Profile residuals use Kit.
Early counts true alerts with >32 ticks before both shot and HP exchange.
Half and second count hits after >32 and >64 ticks to the named outcome.
End of round censors events. Windows may overlap within a round.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarview16 import cues, design, first, labels, run
from history16 import OUT
from rotateroute16 import bootstrap


def sample():
    d, z, ev, fall, killer, gun, g, a, i, x, vis = run()
    shots, heard, fire, hit = cues(z, g, ev)
    t, m, forms = design(d, g, a, i, x, vis, shots, heard)
    truth, _ = labels(d, fall, killer, gun, g, fire, hit, a, i)
    t.update(truth)
    t["blind"] = t["quiet"] & ~vis[a, :3, i].any((1, 2))
    n = len(g["r"])
    limits = g["death"] + 128
    left, right = np.searchsorted(ev[:, 0], [g["r"], g["r"] + 1])
    damage = np.full((n, 10, 10), 999)
    for k, (l, h) in enumerate(zip(left, right, strict=True)):
        _, tick, source, target, weapon, kind, hp = ev[l:h].T
        good = (
            (tick > g["clock"][k])
            & (tick <= limits[k])
            & (source >= 0)
            & (target >= 0)
            & (source // 5 != target // 5)
            & (weapon == 1)
            & (kind == 0)
            & (hp > 0)
        )
        np.minimum.at(damage[k], (source[good], target[good]), tick[good] - g["clock"][k])
    src = killer[t["r"], t["j"]]
    t["answer"] = damage[a, i, src]
    t["from_killer"] = damage[a, src, i]
    t["incoming"] = damage[a, :, i].min(1)
    t["outgoing"] = damage[a, i].min(1)
    t["exchange"] = np.minimum(t["incoming"], t["outgoing"])
    t["fire"] = np.where(t["fire"] <= limits[a] - t["clock"], t["fire"], 999)
    died = t["dead"]
    fired = t["fire"] < 999
    t["step24"] = heard[a, i, 0].sum(1)
    t["gun24"] = heard[a, i, 1].sum(1)
    contact = t["exchange"] < 999
    replied = t["answer"] < 999
    y = dict(
        contact=contact,
        warning=contact & (t["exchange"] > 32) & (t["fire"] > 16),
        engaged=fired,
        risk=died,
        failed=(t["fire"] < t["selfdeath"]) & died & ~t["trade"],
        help=replied & ~died,
        trade=t["trade"],
        other=t["other"],
        won=t["won"],
        reply=replied,
        unanswered=died & ~replied,
        loss=died & fired,
        live=~died & fired,
        silent=died & ~fired,
        safe=~died & t["hit"],
        late_loss=died & (t["selfdeath"] > 32) & (t["fire"] > 16),
        success=t["trade"] & ~died,
    )
    y["linked"] = y["failed"] & (replied | (t["from_killer"] < 999))
    t.update(y)
    np.testing.assert_array_equal(t["hit"], t["outgoing"] < 999)
    return d, a, t, m, forms, heard[a, i], x[a, 2, i, :3], y


def enrich(a, t, m, forms, h, xyz):
    n = len(a)
    here = np.arange(n)
    peer = np.where(np.roll(a, -1) == a, here + 1, np.searchsorted(a, a))
    group = np.searchsorted(a, a)[:, None] + np.arange(4)
    valid = (group < np.searchsorted(a, a, "right")[:, None]) & (group != here[:, None])
    group = np.where(valid, group, here[:, None])
    sep = np.linalg.norm(xyz[group] - xyz[:, None], axis=2)
    close = np.exp(-sep / 500) * valid
    nearest = np.where(valid, sep, 9999).argmin(1)
    near = group[here, nearest]

    def best(k):
        return (t[k][group] * close).max(1)

    t["near"] = np.where(valid.any(1), t["i"][near], -1)
    t["support"] = best("forward")
    t["spacing"] = np.where(valid.any(1), sep[here, nearest], 9999)
    support = np.c_[
        close.max(1),
        close.sum(1),
        best("active"),
        best("ready"),
        best("seen"),
        best("wall"),
        best("forward"),
        best("known"),
        best("shared"),
        best("same"),
        t["support"] * t["forward"],
        (valid & (t["gap"][group] < t["gap"][:, None])).sum(1),
        (valid & t["active"][group]).sum(1),
        t["blind"],
    ]

    def activity(b):
        return np.column_stack(
            [
                b,
                b * t["blind"][:, None],
                b * t["support"][:, None],
                b * np.exp(-t["gap"][:, None] / 600),
                b * t["forward"][:, None],
                b * t["active"][:, None],
            ]
        )

    pool = np.bincount(a, weights=t["step24"])[a]
    sounds = h.reshape(n, -1)
    totals = np.c_[pool, np.bincount(a, weights=t["gun24"])[a]]
    blocks = [m]

    def add(k, ref, x):
        start = sum(v.shape[1] for v in blocks)
        forms[k] = np.r_[forms[ref], start : start + x.shape[1]]
        blocks.append(x)

    add("support", "forward", support)
    add("pool", "support", totals)
    add("p", "pool", activity(sounds))
    add("wrong_sound", "pool", activity(sounds[peer]))
    add("latest", "pool", activity(h[:, :, 0]))
    add("stale_sound", "pool", activity(h[:, :, 2]))
    add("step", "pool", activity(h[:, 0]))
    add("gun", "pool", activity(h[:, 1]))
    return np.column_stack(blocks), forms


def branches(d, t, m, forms, y):
    """Estimate risk conditional on shooting using training examples only.

    Apply each fit to every test row. Factor joint risks by multiplying
    by independently held predicted firing. Observed firing is used only
    to audit the branches. No labels select forecasts at prediction time.
    """
    from exactbridge16 import partners

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_inverse=True, return_index=True)
    sel = y["engaged"]
    targets = ("failed", "live", "help", "success", "trade", "reply", "loss", "safe", "linked")
    target = np.column_stack([y[k] for k in targets])
    assert not target[~sel].any()
    blocks = [np.flatnonzero((g == j) & sel) for j in range(len(ix))]
    gram = np.stack([m[k].T @ m[k] for k in blocks])
    b = np.stack([m[k].T @ target[k] for k in blocks])
    out = {name: np.zeros(target.shape) for name in ("kit", "forward", "p", "pool", "wrong_sound", "frequency")}
    for tr, te in partners(d, r[ix], 0, "both", True):
        cov = gram[tr].sum(0)
        goal = b[tr].sum(0)
        k = np.flatnonzero(te[g])
        for name, mat in out.items():
            if name == "frequency":
                mat[k] = target[tr[g] & sel].mean(0)
                continue
            c = forms[name]
            penalty = np.eye(len(c)) * 30
            penalty[0, 0] = 0
            coef = np.linalg.solve(cov[np.ix_(c, c)] + penalty, goal[c])
            mat[k] = (m[np.ix_(k, c)] @ coef).clip(0, 1)
    return {name: dict(zip(targets, mat.T, strict=True)) for name, mat in out.items()}


def solve():
    d, a, t, m, forms, h, xyz, y = sample()
    m, forms = enrich(a, t, m, forms, h, xyz)
    raw = fit(d, t["r"], m, np.column_stack(list(y.values())), forms)
    p = {key: dict(zip(y, val.T, strict=True)) for key, val in raw.items()}
    for model in ("kit", "forward", "support", "p", "pool", "wrong_sound"):
        t.update({model + "_" + k: v for k, v in p[model].items()})
    q = branches(d, t, m, forms, y)
    p["factor"] = {k: p["p"]["engaged"] * v for k, v in q["p"].items()}
    for tag in ("kit", "frequency", "pool", "wrong_sound"):
        p["fixed_" + tag] = {k: p["p"]["engaged"] * v for k, v in q[tag].items()}
        if tag != "frequency":
            p["action_" + tag] = {k: p[tag]["engaged"] * v for k, v in q["p"].items()}
    t.update({"factor_" + k: v for k, v in p["factor"].items()})
    t.update({"given_" + k: v for k, v in q["p"].items()})
    np.savez_compressed(OUT / "beechview-local.npz", **t)
    return d, t, y, p, q


def compare(d, t, y, p, q, rows):
    for scope, mask in dict(
        all=t["r"] >= 0, blind=t["blind"], visible=t["seen"], firing=t["blind"] & t["engaged"]
    ).items():
        k = np.flatnonzero(mask)
        boot = bootstrap(d, t["r"][k])
        if scope == "firing":
            pairs = [("p", "kit"), ("p", "pool"), ("p", "wrong_sound"), ("p", "forward")]
            pred = q
        else:
            pred = p
            pairs = [
                ("p", "kit"),
                ("p", "forward"),
                ("forward", "reverse"),
                ("forward", "lag"),
                ("forward", "swapped"),
                ("support", "forward"),
                ("pool", "support"),
                ("p", "pool"),
                ("p", "wrong_sound"),
                ("latest", "stale_sound"),
                ("step", "pool"),
                ("gun", "pool"),
                ("factor", "p"),
                ("factor", "fixed_kit"),
                ("factor", "fixed_frequency"),
                ("factor", "fixed_pool"),
                ("factor", "action_pool"),
                ("factor", "action_wrong_sound"),
            ]
        for name, ref in pairs:
            for target, v in pred[name].items():
                if target not in (
                    "contact",
                    "warning",
                    "risk",
                    "failed",
                    "trade",
                    "help",
                    "engaged",
                    "loss",
                    "success",
                    "won",
                    "reply",
                    "live",
                    "linked",
                ):
                    continue
                a = (v[k] - y[target][k]) ** 2
                b = (pred[ref][target][k] - y[target][k]) ** 2
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        model=name,
                        ref=ref,
                        label=target,
                        n=len(k),
                        rate=y[target][k].mean(),
                        a=a.mean(),
                        b=b.mean(),
                        **boot(b - a),
                    )
                )


def alerts(d, t, y, p, rows):
    for label, delay, thresholds in [
        ("contact", "exchange", [0.45, 0.5]),
        ("warning", "exchange", [0.3, 0.4]),
        ("risk", "selfdeath", [0.2, 0.3]),
        ("failed", "selfdeath", [0.15, 0.2]),
        ("linked", "selfdeath", [0.1, 0.15]),
        ("help", "answer", [0.25, 0.3]),
        ("trade", "wait", [0.2, 0.25]),
        ("success", "wait", [0.2, 0.25]),
        ("engaged", "fire", [0.5]),
        ("live", "fire", [0.4]),
        ("reply", "answer", [0.3]),
        ("late_loss", "selfdeath", [0.15]),
    ]:
        for model in ("p", "kit", "forward", "factor"):
            if label not in p[model]:
                continue
            est = p[model][label]
            for limit in thresholds:
                ix = np.flatnonzero(t["blind"] & (est >= limit))
                if len(ix) < 15:
                    continue
                k = ix[first(t["r"][ix], t["clock"][ix], est[ix])]
                target = y[label][k]
                hit = k[target]
                lag = t[delay][hit]
                earliest = np.minimum(t["fire"][hit], t["exchange"][hit])
                rows.append(
                    dict(
                        test="alert",
                        scope="blind",
                        model=model,
                        label=label,
                        cut=limit,
                        n=len(k),
                        a=len(hit),
                        b=est[k].mean(),
                        rate=target.mean(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        half=(lag > 32).sum(),
                        second=(lag > 64).sum(),
                        early=(earliest > 32).sum(),
                        won=t["won"][k].mean(),
                        **bootstrap(d, t["r"][k])(target - est[k]),
                    )
                )


def outcomes(d, t, y, p, rows):
    # Retrospective links only. Win residuals use state at the same
    # initial landmark. They do not account for subsequent confounding.
    failed = t["failed"]
    for name, flag in dict(
        all=t["blind"],
        fired=t["engaged"],
        failed=failed,
        unanswered=failed & ~t["reply"],
        wounded=failed & t["reply"],
        same=failed & t["other"],
        different=failed & ~t["other"],
        lost_after=t["trade"] & t["risk"],
        survived=t["success"],
        hurt_survived=t["help"] & ~t["trade"],
        silent=t["silent"],
        safe=t["safe"],
        covered=t["support"] > 0.5,
    ).items():
        k = np.flatnonzero(t["blind"] & flag)
        if not len(k):
            continue
        rows.append(
            dict(
                test="outcome",
                scope="blind",
                label=name,
                n=len(k),
                rate=t["won"][k].mean(),
                a=t["won"][k].sum(),
                b=p["p"]["won"][k].mean(),
                **bootstrap(d, t["r"][k])(t["won"][k] - p["p"]["won"][k]),
            )
        )


def contrast(d, t, rows):
    # Identical selection rule for every branch. Do not use actual fire
    # in constructing review candidates or assigning opposing profiles.
    use = np.flatnonzero(t["blind"] & (t["p_engaged"] >= 0.40))
    k = use[first(t["r"][use], t["clock"][use], t["p_engaged"][use])]
    diff = t["given_success"] - t["given_failed"]
    variables = {
        name: t[name]
        for name in (
            "gap",
            "hp",
            "ready",
            "allies",
            "foes",
            "speed",
            "error",
            "support",
            "known",
            "step24",
            "gun24",
            "engaged",
            "p_engaged",
            "failed",
            "factor_failed",
            "success",
            "factor_success",
            "won",
            "kit_won",
        )
    }
    variables["advantage"] = t["success"].astype(float) - t["failed"]
    variables["estimated"] = t["factor_success"] - t["factor_failed"]
    variables["residual"] = t["won"] - t["kit_won"]
    profiles = dict(low=k[diff[k] <= -0.1], middle=k[np.abs(diff[k]) < 0.1], high=k[diff[k] >= 0.1])
    assert sum(map(len, profiles.values())) == len(k)
    for name, v in profiles.items():
        boot = bootstrap(d, t["r"][v])
        for label, value in variables.items():
            rows.append(
                dict(
                    test="profile", scope=name, label=label, n=len(v), a=value[v].mean(), **boot(value[v].astype(float))
                )
            )
    # One-to-one greedy matching. Exact series, map, side and
    # readiness. Match on resources, range and initial risk.
    high, low = profiles["high"], profiles["low"]
    strata = d.groupby(["series", "map"]).ngroup().to_numpy()[t["r"]]
    code = (strata * 2 + (t["i"] < 5)) * 2 + t["ready"]
    i, j = np.where(code[high, None] == code[low])
    a, b = high[i], low[j]
    for name, scale in dict(loose=[0.2, 200, 25, 0.2], tight=[0.1, 120, 15, 0.12]).items():
        keys = ("kit_won", "gap", "hp", "p_engaged")
        delta = np.column_stack([(t[key][a] - t[key][b]) / val for key, val in zip(keys, scale, strict=True)])
        dist = np.linalg.norm(delta, axis=1)
        taken = set()
        matched = []
        for idx in np.argsort(dist, kind="stable"):
            if dist[idx] > 1.6:
                break
            if a[idx] not in taken and b[idx] not in taken:
                matched.append(idx)
                taken.update((a[idx], b[idx]))
        if len(matched) < 5:
            continue
        left, right = a[matched], b[matched]
        boot = bootstrap(d, t["r"][left])
        for label, value in variables.items():
            rows.append(
                dict(
                    test="paired",
                    scope=name,
                    label=label,
                    n=len(left),
                    a=value[left].mean(),
                    b=value[right].mean(),
                    **boot(value[left].astype(float) - value[right]),
                )
            )


def attribution(d, t, rows):
    """Was there even a gun damage event linking i to this killer?

    Labels only. A second helper can trade before i fires, so even a
    shot following the death cannot identify an attempted revenge kill.
    """
    key, group = np.unique(t["e"], return_inverse=True)
    ally = np.full(len(key), 999)
    np.minimum.at(ally, group, t["wait"])
    teammate = np.where(t["trade"], 999, ally[group])
    assert np.all(np.bincount(group, weights=t["trade"]) <= 1)
    fired = t["engaged"]
    exchange = (t["answer"] < 999) | (t["from_killer"] < 999)
    lost = t["failed"]
    events = dict(
        failed=lost,
        before=(teammate < t["fire"]) & fired,
        assisted=teammate < 999,
        friend_after=(teammate > t["selfdeath"]) & (teammate < 999),
        verified=exchange & fired,
        unrelated=~exchange & fired,
        response=t["answer"] < 999,
        same=t["other"],
        incoming_first=t["incoming"] < t["fire"],
        alive_fire=t["live"],
        trade=t["trade"],
        success=t["success"],
        won=t["won"],
    )
    ix = np.flatnonzero(t["blind"] & (t["factor_failed"] >= 0.15))
    calls = ix[first(t["r"][ix], t["clock"][ix], t["factor_failed"][ix])]
    for scope, k in dict(
        firing=np.flatnonzero(t["blind"] & fired),
        failed=np.flatnonzero(t["blind"] & lost),
        alerts=calls,
        correct=calls[lost[calls]],
    ).items():
        boot = bootstrap(d, t["r"][k])
        for label, event in events.items():
            rows.append(
                dict(
                    test="attribution",
                    scope=scope,
                    label=label,
                    n=len(k),
                    a=int(event[k].sum()),
                    rate=event[k].mean(),
                    **boot(event[k].astype(float)),
                )
            )


def joint(d, t, p, rows):
    """Proper three-category score for surviving trade / failure / rest.

    Protect simplex by scaling the first two together only if necessary.
    Decompose signed forecast error for survival minus failure outcome.
    """
    ix = np.flatnonzero(t["blind"])
    first_ix = ix[first(t["r"][ix], t["clock"][ix], t["p_engaged"][ix])]

    def vector(u):
        both = np.stack([u["success"], u["failed"]], axis=1).astype(float)
        assert (both >= 0).all()
        both /= np.maximum(1, both.sum(1, keepdims=True))
        return np.c_[both, 1 - both.sum(1)]

    y = vector(t)

    def losses(u):
        err = vector(u) - y
        return dict(joint=(err**2).sum(1), signed=(err[:, 0] - err[:, 1]) ** 2)

    score = losses(p["factor"])
    for ref in ("kit", "p", "fixed_kit", "fixed_frequency", "fixed_pool", "action_pool", "action_wrong_sound"):
        alt = losses(p[ref])
        for scope, k in dict(blind=ix, first=first_ix).items():
            boot = bootstrap(d, t["r"][k])
            for label, value in score.items():
                rows.append(
                    dict(
                        test="score",
                        scope=scope,
                        model="factor",
                        ref=ref,
                        label=label,
                        n=len(k),
                        a=value[k].mean(),
                        b=alt[label][k].mean(),
                        **boot(alt[label][k] - value[k]),
                    )
                )


def main():
    d, t, y, p, q = solve()
    rows = []
    compare(d, t, y, p, q, rows)
    alerts(d, t, y, p, rows)
    outcomes(d, t, y, p, rows)
    contrast(d, t, rows)
    attribution(d, t, rows)
    joint(d, t, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "beechview.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
