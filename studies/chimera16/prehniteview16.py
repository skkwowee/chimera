"""Prehnite. Spectator-only conversion of a teammate's loss into a trade.

Euclase development clocks, frozen 32 ticks after an opposing firearm kill.
Keep living quiet nonkillers on the victim's side with a teammate, original
killer alive, no personal gun HP exchange or shot during the update, and
no personal opponent screen at start or pause. Each row follows one player.
All eligibility is determined by that pause. Horizons are 96 more ticks
or earlier end. Windows can overlap. No future information as inputs.

Primary test: among first unambiguous HP exchanges against the original
killer, does assigning their actual HP to that killer improve the held
Brier for killing that opponent and surviving? A conditional diagnostic,
not an alert. The prospective version multiplies estimated link probability
by conversion chance on ALL clocks. Fixed mass locks the contact model.
Baseline includes friendly bearing cues, both living sides' HP distributions,
equipment, original shooter's current weapon proxies, pose, motion and
pair geometry. Health assignment is hidden in the control. Compare against
status at the kill, another living opponent, and distance-weighted HP.
Uniform adds the average of the killer HP basis over living enemies,
allowing threshold terms at identical complexity without assignment.
Pre uses killer HP at 16 ticks before the death. Frozen uses the kill tick.
Only damage labels use the future opponent identity. Observer-only hidden
geometry and equipment cannot be presented as a player's knowledge.

No return kill is credited if first exchange was with someone else or
ambiguous. Ties and missing outcomes count as failures. Conditioning
is never used for alert selection. Series intervals bootstrap fixed forecasts.
Strict excludes both teams, tournament and map. Positive gains lower Brier.
Call rows give observed minus forecast, first per round by threshold.
Diagnostic rows give observed minus control forecast. Initial low HP in
diagnostics means <=35 at the forecast, readiness is an approximate
positive clip without reload or flash, not a confirmed firing timer.
"""

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from camelliaview16 import first
from dahliaview16 import load, norm
from euclaseview16 import design, outcomes
from exactbridge16 import partners
from history16 import OUT
from monaziteview16 import sample
from rotateroute16 import bootstrap
from salalbank16 import geometry
from varisciteview16 import ridge


def data():
    d, t, y = sample()
    q = outcomes(t, y)
    mask = t["eligible"]
    t = {k: v[mask] for k, v in t.items()}
    y = {k: v[mask] for k, v in y.items()}
    goal = y["link"] & q["trade_live"][mask]
    y.update(goal=goal, safe=q["safe"][mask], trade=q["trade"][mask] & y["link"])
    friendly = design(t)["focus"]
    event, _ = load()
    idx = {(r, tick): j for j, (r, tick) in enumerate(zip(event["r"], event["tick"], strict=True))}
    e = np.array([idx[(r, k - 32)] for r, k in zip(t["r"], t["tick"], strict=True)])
    k = event["i"][e]
    assert (k // 5 != t["i"] // 5).all()
    x = tracks(event)
    np.testing.assert_array_equal(x[e, 7, t["i"]], t["own"][:, 3])
    np.testing.assert_array_equal(x[e, 7, :, 5] > 0, t["live"])
    uniq, g = np.unique(e, return_inverse=True)
    view = geometry(d, x[uniq, 7:8], event["r"][uniq], event["seconds"][uniq, None] + 0.5)[:, 0]
    context = dict(before=x[e, 1, k, 5], now=x[e, 7], past=x[e, 3], yaw=x[e, 5, k, 3], killer=k, geom=view[g])
    return d, t, y, friendly, context


def hp(v):
    return np.c_[v / 100, v <= 25, v <= 50, v <= 75]


def gear(v):
    return np.c_[
        v[:, 6] / 100,
        v[:, 7] / 5000,
        v[:, 8].clip(0, 40) / 30,
        v[:, 8] <= 0,
        (v[:, 8] > 0) & (v[:, 8] <= 4),
        v[:, 9:12],
        v[:, 14] > 0,
        v[:, 14].clip(0, 3) / 3,
    ]


def features(t, y, friendly, z):
    now = z["now"]
    past = z["past"]
    live = t["live"]
    k = z["killer"]
    i = t["i"]
    n = len(i)
    ix = np.arange(n)
    enemy = (np.arange(10) // 5 == k[:, None] // 5) & live
    ally = live & ~enemy
    rest = enemy & (np.arange(10) != k[:, None])
    health = now[:, :, 5]
    eq = now[:, :, 7]
    h = health[ix, k]
    prev = past[ix, k, 5]
    assert (h > 0).all() and (health[ix, i] > 0).all()
    t.update(h=h, before=z["before"], initial=prev, multiple=rest.any(1), opponents=enemy.sum(1))

    def roster(mask):
        values = np.sort(health * mask, axis=1)[:, -5:]
        economy = np.sort(eq * mask, axis=1)[:, -5:]
        return np.c_[
            values / 100,
            economy / 5000,
            (health * mask).sum(1) / 500,
            (eq * mask).sum(1) / 25000,
            ((health <= 35) & mask).sum(1),
            ((health <= 75) & mask).sum(1),
            ((now[:, :, 8] > 0) & mask).sum(1),
            ((now[:, :, 9] > 0) & mask).sum(1),
            ((now[:, :, 14] > 0) & mask).sum(1),
        ]

    dist = norm(now[:, :, :3] - now[ix, i, None, :3])
    pressure = np.exp(-dist / 600)
    near = np.where(rest, dist, 99999).argmin(1)
    near = np.where(rest.any(1), near, k)
    close = np.where(enemy, dist, 99999).argmin(1)
    shade = (health * pressure * enemy).sum(1) / (pressure * enemy).sum(1).clip(min=1e-8)
    rng = np.random.default_rng(22)
    wrong = np.where(rest.any(1), np.where(rest, rng.random((n, 10)), 2).argmin(1), k)
    geo = z["geom"]
    current = now[ix, k]
    before = past[ix, k]
    diff = current[:, :3] - now[ix, i, :3]
    aim = geo[ix, i, k]
    back = geo[ix, k, i]
    delta = np.deg2rad(current[:, 3] - before[:, 3])
    other = geo[ix, i]
    incoming = geo[ix, :, i]
    allies = geo[ix, :, k]
    distance = dist[ix, k]
    proximity = np.c_[
        distance.clip(0, 3000) / 1500,
        pressure[ix, k],
        diff[:, 2].clip(-250, 250) / 250,
        np.sort(dist * enemy, axis=1)[:, -5:].clip(0, 3000) / 1500,
        (pressure * enemy).max(1),
        (pressure * enemy).sum(1),
    ]
    motion = np.c_[
        norm(current[:, :3] - before[:, :3]) / 125,
        np.sin(delta),
        np.cos(delta),
        np.cos(np.deg2rad(current[:, 3] - z["yaw"])),
        current[:, 4] / 90,
        norm(before[:, :3] - past[ix, i, :3]).clip(0, 3000) / 1500,
    ]

    def pool(v, mask):
        return (v * mask[:, :, None]).max(1)

    equip = gear(current)
    base = np.c_[
        friendly,
        roster(enemy),
        roster(ally),
        proximity,
        motion,
        aim,
        back,
        pool(other, enemy),
        pool(incoming, enemy),
        pool(allies, t["ally"]),
    ]
    common = np.c_[base, equip]
    actual = np.c_[common, hp(h)]
    value = hp(h)
    expected = (hp(health.flatten()).reshape(n, 10, -1) * enemy[:, :, None]).sum(1) / enemy.sum(1)[:, None]
    assert (z["before"] > 0).all()
    known = np.c_[common, expected]
    # Last pre-impact status, to separate health already low from loss
    # sustained during the fatal duel and subsequent half second.
    pre = hp(z["before"])
    own = health[ix, i]
    # No ordering or name of a hidden slot is passed to any learner.
    return dict(
        friendly=friendly,
        base=common,
        actual=actual,
        uniform=known,
        pre=np.c_[common, pre],
        full_history=np.c_[actual, pre, hp(prev)],
        no_gear=np.c_[base, value],
        frozen=np.c_[common, hp(prev)],
        wrong=np.c_[common, hp(health[ix, wrong])],
        other=np.c_[common, hp(health[ix, near])],
        low=np.c_[common, h <= 35],
        nearest=np.c_[common, hp(health[ix, close])],
        weighted=np.c_[common, hp(shade)],
        soft=np.c_[actual, h < own, (own - h) / 100, value * pressure[ix, k, None], value * aim[:, 4, None]],
        only_hp=np.c_[friendly, roster(enemy), roster(ally), value],
    )


def fit(d, t, y, x):
    r = t["r"]
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(g, return_index=True, return_inverse=True)
    groups = r[ix]
    maps = d["map"].to_numpy()[groups]
    folds = dict(
        strict=list(partners(d, groups, 0, "both", True)),
        teams=list(partners(d, groups, 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for sets in folds.values():
        assert (sum(test.astype(int) for _, test in sets) == 1).all()
    pred = {s: {} for s in folds}
    link = y["link"]
    labels = dict(
        goal=y["goal"],
        trade=y["trade"],
        damage_first=link & (y["role"] == 1),
        fall=link & y["death"],
        late=y["goal"] & (y["lag"] >= 64),
        win=y["win"],
        link=link,
    )
    target = np.column_stack(list(labels.values())).astype(float)
    for key, m in x.items():
        total = ridge(m, target, r >= 0, b, folds, 90, True)
        conversion = ridge(m, target, link, b, folds, 60, True)
        for split in folds:
            joint = total[split].clip(0, 1)
            c = conversion[split].clip(0, 1)
            pred[split][key] = dict(direct=joint, conditional=c, product=c * joint[:, -1, None])
        if key in ("actual", "base", "wrong", "frozen"):
            branches = [ridge(m, target[:, :1], link & (y["role"] == role), b, folds, 60, True) for role in (0, 1)]
            for split in folds:
                p = pred[split][key]
                q = p["conditional"][:, 2]
                p["receive"], p["deal"] = [branch[split][:, 0].clip(0, 1) for branch in branches]
                p["mix"] = q * p["deal"] + (1 - q) * p["receive"]
                p["forecast"] = p["mix"] * p["direct"][:, -1]
    for methods in pred.values():
        for v in methods.values():
            v["fixed"] = v["conditional"] * methods["base"]["direct"][:, -1, None]
    return labels, pred


def compare(d, t, y, labels, pred, rows):
    for split, forms in pred.items():
        for method in ("conditional", "product", "fixed", "direct"):
            if split != "strict" and method == "direct":
                continue
            obs = y["link"] if method == "conditional" else t["r"] >= 0
            for scope, use in dict(
                all=obs,
                multiple=obs & t["multiple"],
                duel=obs & (t["h"] != t["before"]),
                updated=obs & (t["h"] != t["initial"]),
                low=obs & (t["h"] <= 35),
                hidden=obs & ~t["team_screen"] & ~t["interim"],
            ).items():
                if scope != "all" and (split != "strict" or method not in ("conditional", "product")):
                    continue
                ci = bootstrap(d, t["r"][use])
                for j, (name, truth) in enumerate(labels.items()):
                    if (scope != "all" or split != "strict") and name != "goal":
                        continue
                    if method in ("product", "fixed") and name in ("win", "link"):
                        continue
                    if method == "conditional" and name == "link":
                        continue
                    err = {k: (f[method][use, j] - truth[use]) ** 2 for k, f in forms.items()}
                    refs = ["base", "wrong", "frozen"]
                    if scope == "all" and split == "strict" and name == "goal":
                        refs.extend(
                            [
                                "uniform",
                                "pre",
                                "full_history",
                                "friendly",
                                "no_gear",
                                "other",
                                "low",
                                "nearest",
                                "weighted",
                                "soft",
                                "only_hp",
                            ]
                        )
                        if method == "product":
                            refs.append("direct")
                            err["direct"] = (forms["actual"]["direct"][use, j] - truth[use]) ** 2
                    if scope == "duel":
                        refs.append("pre")
                    for ref in refs:
                        a, b = err["actual"], err[ref]
                        rows.append(
                            dict(
                                scope=scope,
                                split=split,
                                method=method,
                                ref=ref,
                                target=name,
                                n=use.sum(),
                                events=truth[use].sum(),
                                brier=a.mean(),
                                base=b.mean(),
                                **ci(b - a),
                            )
                        )


def calls(d, t, y, pred, rows):
    models = pred["strict"]
    r = t["r"]
    goal = y["goal"]
    for key in ("actual", "base", "wrong", "frozen", "friendly"):
        score = models[key]["product"][:, 0]
        for cut in (0.05, 0.1, 0.2, 0.3, 0.4):
            a = first(r, t["tick"], score, score >= cut)
            if len(a) < 10:
                continue
            hit = a[goal[a]]
            miss = a[~goal[a]]
            rows.append(
                dict(
                    scope="calls",
                    split="strict",
                    method="product",
                    ref=key,
                    target="goal",
                    n=len(a),
                    possible=len(np.unique(r)),
                    events=len(hit),
                    rate=len(hit) / len(a),
                    pred=score[a].mean(),
                    late=(y["lag"][hit] >= 64).sum(),
                    clean=((y["lag"][hit] >= 64) & (y["fire"][hit] >= 64)).sum(),
                    cut=cut,
                    median=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                    failed_link=(~y["link"][miss]).sum(),
                    **bootstrap(d, r[a])(goal[a] - score[a]),
                )
            )
            if key == "actual":
                for ref in ("base", "frozen"):
                    other = models[ref]["product"][a, 0]
                    a1 = (goal[a] - score[a]) ** 2
                    b1 = (goal[a] - other) ** 2
                    rows.append(
                        dict(
                            scope="same_calls",
                            split="strict",
                            method="product",
                            ref=ref,
                            target="goal",
                            n=len(a),
                            cut=cut,
                            events=len(hit),
                            brier=a1.mean(),
                            base=b1.mean(),
                            **bootstrap(d, r[a])(b1 - a1),
                        )
                    )
                if cut == 0.1:
                    change = score - models["base"]["product"][:, 0]
                    for chosen in (hit[(y["lag"][hit] >= 64) & (y["fire"][hit] >= 64)], hit, miss):
                        if not len(chosen):
                            continue
                        i = chosen[change[chosen].argmax()]
                        game = d.iloc[r[i]]
                        print(
                            game.pair,
                            game["map"],
                            game["round"],
                            t["tick"][i],
                            t["i"][i] + 1,
                            "killer HP",
                            t["initial"][i],
                            t["h"][i],
                            "listener HP",
                            t["own"][i, 3, 5],
                            "forecast",
                            score[i],
                            "base",
                            score[i] - change[i],
                            "fire",
                            y["fire"][i],
                            "hp",
                            y["lag"][i],
                            "first",
                            y["who"][i] + 1,
                            "role",
                            y["role"][i],
                            "goal",
                            goal[i],
                            "won",
                            y["win"][i],
                            flush=True,
                        )


def audit(d, t, y, z, labels, pred, rows):
    """Descriptive attrition and fixed forecast residuals. Damage order
    and realized contact are retrospective stratifiers only. Low HP and
    shooting first are not random and these contrasts are not causal.
    """
    p = pred["strict"]
    r = t["r"]
    k = z["killer"]
    gun = z["now"][np.arange(len(r)), k]
    ready = (gun[:, 8] > 0) & (gun[:, 9] == 0) & (gun[:, 14] <= 0)
    for key, flag in dict(
        low=t["h"] <= 35,
        high=t["h"] > 35,
        full=t["h"] == 100,
        fresh_loss=t["before"] > t["h"],
        ready=ready,
        unready=~ready,
    ).items():
        for task, active in dict(
            all=r >= 0, contact=y["link"], dealt=y["link"] & (y["role"] == 1), taken=y["link"] & (y["role"] == 0)
        ).items():
            use = flag & active
            if use.sum() < 10:
                continue
            ci = bootstrap(d, r[use])
            for j, (target, truth) in enumerate(labels.items()):
                if (
                    target not in ("goal", "damage_first", "win", "link")
                    or (task != "all" and target == "link")
                    or (task in ("dealt", "taken") and target != "goal")
                ):
                    continue
                method = "conditional" if task != "all" else ("direct" if target in ("link", "win") else "product")
                score = p["actual"][method][use, j]
                other = p["base"][method][use, j]
                rows.append(
                    dict(
                        scope=key,
                        split="diagnostic",
                        method=task,
                        target=target,
                        n=use.sum(),
                        events=truth[use].sum(),
                        pred=score.mean(),
                        base=other.mean(),
                        rate=truth[use].mean(),
                        **ci(truth[use] - other),
                    )
                )
    # First forecast opportunities and equal-series weighting.
    primary = labels["goal"]
    a = first(r, t["tick"], np.zeros(len(r)), y["link"])
    for key, idx in dict(
        first_link=a,
        link=np.flatnonzero(y["link"]),
        global_clock=first(r, t["tick"], p["base"]["product"][:, 0], r >= 0),
    ).items():
        method = "conditional" if key != "global_clock" else "product"
        delta = (p["base"][method][idx, 0] - primary[idx]) ** 2 - (p["actual"][method][idx, 0] - primary[idx]) ** 2
        group = pd.factorize(d.series.iloc[r[idx]])[0]
        mass = np.bincount(group)
        by = np.bincount(group, delta) / mass
        loo = (delta.sum() - by * mass) / (len(idx) - mass)
        rows.append(
            dict(
                scope=key,
                split="sensitivity",
                method=method,
                target="goal",
                n=len(idx),
                events=primary[idx].sum(),
                equal=by.mean(),
                drop_min=loo.min(),
                drop_max=loo.max(),
                **bootstrap(d, r[idx])(delta),
            )
        )


def branches(d, t, y, pred, rows):
    """Decompose conversion into dealt-first versus received-first paths.

    Both branches train only on qualifying outcomes in training series.
    Mix uses predicted ordering and forecast also integrates over link.
    Receive and deal rows condition retrospectively on observed order.
    """
    for split, forms in pred.items():
        link = y["link"]
        for method, use in dict(
            receive=link & (y["role"] == 0), deal=link & (y["role"] == 1), mix=link, forecast=link | ~link
        ).items():
            truth = y["goal"][use]
            ci = bootstrap(d, t["r"][use])
            err = (forms["actual"][method][use] - truth) ** 2
            alternatives = {name: forms[name][method] for name in ("base", "wrong", "frozen")}
            if method == "mix":
                alternatives["no_order"] = forms["actual"]["conditional"][:, 0]
            if method == "forecast":
                alternatives["no_order"] = forms["actual"]["product"][:, 0]
            for name, p in alternatives.items():
                base = (p[use] - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope="order",
                        method=method,
                        target="goal",
                        ref=name,
                        n=use.sum(),
                        events=truth.sum(),
                        brier=err.mean(),
                        base=base.mean(),
                        **ci(base - err),
                    )
                )


def main():
    d, t, y, f, z = data()
    x = features(t, y, f, z)
    labels, pred = fit(d, t, y, x)
    rows = []
    compare(d, t, y, labels, pred, rows)
    calls(d, t, y, pred, rows)
    audit(d, t, y, z, labels, pred, rows)
    branches(d, t, y, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "prehniteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
