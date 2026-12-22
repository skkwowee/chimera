"""Wollastonite. Is incoming damage a different problem behind cover?

Development spectator study using Bustamite's first missed firearm
reports by a living shooter 1..16 ticks after their opposing kill. Score
the first incoming opposing gun damage source within the following 64
ticks or round end, including no damage. All clocks qualify without a
future survival or activity requirement. Split ties evenly. Joint Brier
sums all source and no-hit squared errors. Gate scores damage by anyone.

Projected uses Bustamite's pooled binary damage gate. Group splits its
slopes for every input after the twelve common resource and post-kill
features. The two groups are potential and covered. Potential requires
any of the following from at least one living rival to the shooter:
a static head, torso or shoulder ray clear of walls now (even in smoke),
or a clear ray after projecting both players +16 or +32 ticks with
smoke held fixed. Thus Covered is conservative. Static map, approximate
smoke ellipsoids, stance and linear motion from past poses with strides
stopped by the static mesh. Ignore acceleration and dynamic obstacles.
A ray does not identify player perception, tactical intent or causation.

For the following controls retain all present and projected cues and
change only the split. Clean respects smoke now as well. Wall uses wall
clearance now. Back substitutes reverse displacement at both horizons.
Actor and Rival project just that party. Aim splits on any opponent
aligned to the shooter within -6 log(.3) degrees. Flags adds separate
clear-now, wall and future indicators plus the Group indicator to the
unsplit gate. Refits use pooled scaling on training rows after masking.
Fixed_back changes Group membership at scoring without a refit.

Hold Bustamite's conditional source model fixed for these comparisons.
Role tests instead fix the Group damage gate while changing the choice
of source. Separate refits choice within each group. Rotate cycles just
projected ray results among living rivals with count intact. Reverse
uses negative strides. Shooter and Opponents project only that party.
For role tests Conditional measures performance given damage. Error is
one minus top-source credit. Always evaluate First on the initial clock
in a round before filtering. Multi requires at least two rivals. Fresh
requires current smoke-adjusted blockage and a projected opening.

Death and Win integrate no-damage and rival-specific forecasts against
Bustamite's common training-only conditional death and shooter-side
victory models. Unnamed omits source terms from that pricing using
Group's injury probability. Direct fits both outcomes from the same
input features as the Group gate. No future flags at scoring. Strict
excludes both teams, event and map. Teams allows map. Maps excludes
map alone. Loss differences favor the second model. Series intervals
resample 10,000 times with forecasts fixed, unadjusted for model search.

Calibration and alarms give predicted then observed rates. ECE uses
clock-weighted absolute top-source gaps with cutoffs .10, .25, .50 and
.75. Threshold alerts issue the highest source probability on the first
crossing tick per round. Hits include tied first damage by the named
source. Median hit lead in seconds at 64 Hz. Exploratory examples.
"""

import bustamitecue16 as f
import numpy as np
import pandas as pd
from bustamitecue16 import choice, development, e, g, m, p


def gates(b, named, aggregate):
    raw = aggregate["projected"]
    core = b["forms"]["resources"]
    assert core.shape[1] == 12
    np.testing.assert_array_equal(raw[:, :12], core)
    now = b["clear"]
    soon = b["future"].any(1)
    wall = named["projected"][:, :, 22].astype(bool).any(1)
    group = wall | soon
    assert not np.any(now & ~wall)
    b.update(potential=group, covered=~group, fresh=~now & soon, smoke_only=wall & ~(now | soon))
    print("groups", flush=True)
    for key in ("potential", "covered", "fresh", "smoke_only"):
        print(key, b[key].sum(), (b[key] & b["hit"]).sum(), flush=True)

    def split(h):
        return np.c_[core, raw[:, 12:] * h[:, None], raw[:, 12:] * (~h)[:, None]]

    def projected_by(name):
        future = named[name][:, :, [28, 34]].any((1, 2))
        return split(wall | future)

    aim = ((named["projected"][:, :, 0] > 0.3) & b["enemy"]).any(1)
    return dict(
        projected=raw,
        group=split(group),
        clean=split(now | soon),
        wall=split(wall),
        back=projected_by("reverse"),
        actor=projected_by("actor"),
        rival=projected_by("rival"),
        aim=split(aim),
        flags=np.c_[raw, now, wall, soon, group],
    )


def fit(b, named, inputs, cv, wide):
    enemy = b["enemy"]
    hit = b["hit"]
    truth = b["truth"]
    n = len(truth)
    potential = b["potential"]
    defs = dict(common="projected", rotate="rotate", reverse="reverse", shooter="actor", opponents="rival")
    if not wide:
        defs = {key: defs[key] for key in ("common", "rotate", "opponents")}
    roles = {key: np.zeros_like(truth) for key in [*defs, "separate"]}
    gates = {}
    core = b["forms"]["resources"]
    outcomes = b["y"][:, 3:5]
    prices = np.zeros((n, 11, 2))
    binary = np.zeros((n, 2, 2))
    direct = np.zeros((n, 2))
    for tr, te in zip(*cv, strict=True):
        table = f.prices(b, core, tr, te)
        prices[te] = table["source"]
        binary[te] = table["unnamed"]
        test = te & enemy.any(1)
        for name, z in inputs.items():
            if not wide and name not in ("projected", "group", "flags", "back"):
                continue
            x, st = m.transform(z, tr)
            theta = m.logistic(x, hit[tr], penalty=120)
            gates.setdefault(name, np.zeros(n))[test] = m.expit(st(z[test]) @ theta)
            if name == "group":
                coef = np.column_stack([m.logistic(x, v, penalty=120) for v in outcomes[tr].T])
                direct[te] = m.expit(st(z[te]) @ coef)
                gates.setdefault("fixed_back", np.zeros(n))[test] = m.expit(st(inputs["back"][test]) @ theta)

        def assign(key, label, mask, tr=tr, test=test):
            x = named[label]
            use = tr & hit & mask
            idx = test & mask
            if not idx.any():
                return
            model = choice(x[use], truth[use], enemy[use], 10)
            roles[key][idx] = model(x[idx], enemy[idx])

        for key, label in defs.items():
            assign(key, label, np.ones(n, bool))
        for mask in (potential, ~potential):
            assign("separate", "projected", mask)
    for v in roles.values():
        assert not (v[~enemy] != 0).any()
        np.testing.assert_allclose(v.sum(1), enemy.any(1), atol=1e-7)
    for v in gates.values():
        assert np.all(v[enemy.any(1)] > 0) and (v <= 1).all() and not v[~enemy.any(1)].any()

    def assemble(g, q):
        return np.c_[1 - g, g[:, None] * q]

    joint = {key: assemble(risk, roles["common"]) for key, risk in gates.items()}
    gamma = gates["group"]
    joint.update({key: assemble(gamma, v) for key, v in roles.items() if key != "common"})
    for v in joint.values():
        np.testing.assert_allclose(v.sum(1), 1)
    outcome = {key: (v[:, :, None] * prices).sum(1) for key, v in joint.items()}
    outcome["direct"] = direct
    outcome["unnamed"] = (np.c_[1 - gamma, gamma][:, :, None] * binary).sum(1)
    return roles, joint, outcome


def alarm(rows, b, joint, name, scope, eligible):
    table = joint[name][:, 1:]
    who = table.argmax(1)
    pr = table.max(1)
    ids = np.arange(len(pr))
    y = b["truth"][ids, who]
    for cut in (0.25, 0.5):
        idx = e.first_crossing(b, np.where(eligible, pr, 0), cut)
        if not len(idx):
            continue
        ok = y[idx] > 0
        wrong = b["hit"][idx] & ~ok
        missing = ~b["hit"][idx]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope=scope,
                design=name,
                endpoint="source",
                n=len(idx),
                threshold=cut,
                one=pr[idx].mean(),
                two=y[idx].mean(),
                hits=ok.sum(),
                wrong=wrong.sum(),
                no_hit=missing.sum(),
                rounds=len(np.unique(b["r"][eligible])),
                median_s=np.median(b["events"][idx[ok], 1]) / 64 if ok.any() else np.nan,
            )
        )
        if scope == "all" and name == "group" and cut == 0.25:
            for flag, mask in (("hit", ok), ("wrong", wrong), ("no_hit", missing)):
                z = idx[mask]
                if not len(z):
                    continue
                ref = joint["projected"][:, 1:].max(1)
                q = z[np.argmax((pr - ref)[z])]
                row = b["frame"].iloc[q]
                print(
                    "replay",
                    flag,
                    row.series,
                    row.demo,
                    row["round"],
                    b["t"][q],
                    g.slot(b["actor"][q]),
                    g.slot(who[q]),
                    "source",
                    [g.slot(i) for i in np.flatnonzero(b["truth"][q])],
                    "potential",
                    b["potential"][q],
                    "fresh",
                    b["fresh"][q],
                    "risk",
                    round(float(ref[q]), 5),
                    round(float(pr[q]), 5),
                    "events",
                    b["events"][q],
                    "won",
                    bool(b["y"][q, 4]),
                    flush=True,
                )


def report(rows, b, split, roles, joint, outcome):
    hit = b["hit"]
    truth = b["truth"]
    y = b["y"][:, 3:5]
    target = np.c_[~hit, truth]
    ids = np.arange(len(hit))
    loss = {}
    cond = {}
    for name, v in roles.items():
        cond[name] = np.c_[((v - truth) ** 2).sum(1), 1 - truth[ids, v.argmax(1)]]
    for name, v in joint.items():
        loss[name] = np.c_[((v - target) ** 2).sum(1), (v[:, 0] - target[:, 0]) ** 2, ((v[:, 1:] - truth) ** 2).sum(1)]
        if split != "strict" or name not in ("projected", "group", "flags", "separate", "clean", "wall"):
            continue
        pr = v[:, 1:].max(1)
        credit = truth[ids, v[:, 1:].argmax(1)]
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            ["gate", "top", "death", "win"],
            np.c_[1 - v[:, 0], pr, outcome[name]],
            np.c_[hit, credit, y],
        )
        bins = np.digitize(pr, [0.1, 0.25, 0.5, 0.75])
        gaps = np.bincount(bins, weights=credit - pr, minlength=5)
        rows.append(
            dict(
                panel="ece",
                split=split,
                scope="all",
                design=name,
                endpoint="top",
                n=len(ids),
                one=abs(gaps).sum() / len(ids),
            )
        )
        for i in range(5):
            q = bins == i
            g.summarize(
                rows,
                b["frame"].iloc[q],
                "calibration",
                split,
                "bin_" + str(i),
                name,
                ["top"],
                pr[q, None],
                credit[q, None],
            )
        for scope, eligible in (("all", np.ones(len(ids), bool)), ("fresh", b["fresh"]), ("covered", b["covered"])):
            alarm(rows, b, joint, name, scope, eligible)
    effects = {name: (v - y) ** 2 for name, v in outcome.items()}
    scopes = dict(
        all=ids, first=e.first(b, ids), potential=np.flatnonzero(b["potential"]), covered=np.flatnonzero(b["covered"])
    )
    if split == "strict":
        scopes.update(
            multi=np.flatnonzero(b["multi"]),
            fresh=np.flatnonzero(b["fresh"]),
            smoke_only=np.flatnonzero(b["smoke_only"]),
        )
    for scope, idx in scopes.items():
        arms = [(key, "group") for key in ("projected", "flags", "back", "rotate", "opponents", "separate")]
        if scope in ("all", "first"):
            arms += [
                (key, "group") for key in ("clean", "wall", "fixed_back", "actor", "rival", "aim", "reverse", "shooter")
            ]
        p.score(rows, b, split, scope, idx, arms, loss, ["joint", "gate", "source"], "damage")
        p.score(
            rows,
            b,
            split,
            scope,
            idx,
            arms + [("direct", "group"), ("unnamed", "group")],
            effects,
            ["death", "win"],
            "consequence",
        )
        compare = [(key, "common") for key in ("rotate", "reverse", "shooter", "opponents", "separate")]
        p.score(rows, b, split, scope, idx[hit[idx]], compare, cond, ["brier", "error"], "conditional")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    scope=scope,
                    split=split,
                    design="observed",
                    endpoint="damage",
                    n=len(idx),
                    hits=hit[idx].sum(),
                    death=y[idx, 0].sum(),
                    wins=y[idx, 1].sum(),
                )
            )


def main():
    d = development()[0]
    b = p.sample(d)
    named, aggregate = f.dataset(b)
    inputs = gates(b, named, aggregate)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        bank = fit(b, named, inputs, cv, split == "strict")
        report(rows, b, split, *bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "wollastonitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
