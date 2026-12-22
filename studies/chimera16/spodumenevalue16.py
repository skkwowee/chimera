"""Spodumene. Does local intervention survive the other fights?

Primary, fixed before scoring: Compound vs matched Direct, strict
development round-win Brier. At two seconds after each injury, include
any additional wounded survivor while play continues as in Andradite.
Keep its nominated threat based on distance, estimated sight, aim,
recent hits and ammunition. Unlike Andradite, an intervention means a
living teammate kills the threat by gunfire before the next opposing
gun damage to this player, even when this player later dies. Exact ties
do not qualify. All outcomes stop at the earlier of 192 more ticks or
round end. No requirement of enemy intent or actual perception.

Estimate the joint probability of intervention and net man advantage
gained, flat or lost across the entire map. Condition on backup under
pressure, economic value and team size. Fit prices for all six
hypothetical transitions on realized training labels only and integrate
them at prediction time. Margin omits the intervention. Simple omits
the margin. Fixed omits intervention interactions. Observed variants
are retrospective information diagnostics only. Wrong and Lag change
only the intervention estimator, retaining the same transition prices,
current pressure and nominated threat. Wrong uses another living rival's
teammate angles, Lag measures those angles half a second earlier.
The direct round model sees the same current tactical features.
Filled means the local intervention happened and friendly numbers
improved relative to the opponent. No current-round outcome enters
forecasting. Zero and negative margins include deaths elsewhere,
not necessarily direct trades. Price differences are associations.

Secondary direct ablations separate count and relative economy (level),
proximity (ranges), and pressure from all other engagements. Angle
controls preserve the original threat and potential helper, positions,
loads, flash and screens, changing only the added pressure block's view
angles by cycling them among live teammates or replacing them by those
from 32 ticks earlier. The old baseline retains its focal angles.
Shift compares intervention and no-intervention prices on clocks with
a living ally. Within fixes the margin distribution to the no-intervention
estimate. These extrapolations need not have common support. Call40 is
the first per round with predicted Filled >=.40, breaking tick ties by
larger score then row order. Delayed means lead >=32 ticks to the
teammate's gun kill among successes. All subgroups are exploratory.

Spectator inputs include hidden information. Overlapping replay
observations count separately except First per round, ties to row
order. Strict removes shared event, teams and map. Clean also removes
shared players. Team and map panels overlap. Series bootstrap at
fixed predictions, development only.
"""

import numpy as np
import pandas as pd
from andraditevalue16 import OUT, SPLIT, boot, events, geometry, prepare, v
from gapfresh16 import rotate
from salalbank16 import degrees, frame
from scipy.special import expit


def bank():
    z = v.setup()
    x = prepare(z)
    t = z["t"]
    a, j, r, who, tick, top, opp, ally = [x[k] for k in ("a", "j", "r", "who", "tick", "top", "opp", "ally")]
    n = len(a)
    row = np.arange(n)
    slot = np.arange(10)
    order = t["order"][a]
    idx, inv = np.unique(a, return_inverse=True)
    with np.load(OUT / "refugegrid-local.npz") as f:
        states = f["x"]
        lag = states[t["e"][a], f["off"].searchsorted(96)][row[:, None], order, 3:5]
        poses = states[t["e"][idx], f["off"].searchsorted(128)]
        poses = poses[np.arange(len(idx))[:, None], t["order"][idx]]
    g = geometry(z["d"], poses[:, None], z["r"][idx], z["clock"][idx, None] + 2)[:, 0][inv]
    pos = poses[inv]
    live = pos[:, :, 5] > 0
    rival = x["rival"]
    own = live & ~rival
    friend = own & (slot != j[:, None])
    threat = (order == top[:, None]).argmax(1)
    assert rival[row, threat].all()
    others = rival & (slot != threat[:, None])
    count = own.sum(1)
    away = rival.sum(1)
    equal = count == away
    # Observed outcome labels. No conditioning on a future loss.
    _, fall, killer, gun = events(z["d"], t)
    left = fall[r[:, None], order] - tick[:, None]
    np.testing.assert_array_equal(live, left > 0)
    dead = (left <= 192) & live
    delta = (dead & rival).sum(1) - (dead & own).sum(1)
    margin = np.sign(delta).astype(int)
    intercept = (
        (opp < x["gap"])
        & (opp <= 192)
        & gun[r, top]
        & (ally >= 0)
        & (ally != who)
        & (ally // 5 == who // 5)
        & (fall[r, ally.clip(0)] > fall[r, top])
    )
    np.testing.assert_array_equal(intercept & ~x["target"]["firstkill"], x["target"]["preempt"])
    filled = intercept & (margin > 0)
    assert not (intercept & ~x["can"]).any()
    helper_loss = intercept & (fall[r, ally.clip(0)] <= tick + 192)
    traded = (
        helper_loss
        & (fall[r, ally.clip(0)] - fall[r, top] <= 64)
        & gun[r, ally.clip(0)]
        & (killer[r, ally.clip(0)] >= 0)
        & (killer[r, ally.clip(0)] // 5 == top // 5)
    )
    traded &= fall[r, killer[r, ally.clip(0)].clip(0)] > fall[r, ally.clip(0)]
    # Only current state below.
    armed = (pos[:, :, 8] > 0) & (pos[:, :, 9] == 0)
    cost = pos[:, :, 7].clip(0, 6000) / 4500
    weak = pos[:, :, 5] <= 30
    edge = g[:, :, :, 6] * (0.4 + 0.6 * armed[:, :, None])
    adjacent = g[:, :, :, 0]
    opposite = slot[None, :, None] // 5 != slot[None, None, :] // 5
    pressure = (edge * opposite).max(1)
    approach = (adjacent * opposite).max(1)

    def summary(mask, pressure):
        return np.c_[
            (pressure * mask).max(1),
            (pressure * mask).sum(1),
            (approach * mask).max(1),
            ((pressure > 0.15) & mask).sum(1),
            (pressure * mask * weak).sum(1),
        ]

    # Candidate helping player selected without any future shot.
    aim = edge[row, :, threat]
    priority = aim + 0.3 * adjacent[row, :, threat] + 0.1 * g[row, :, threat, 4]
    helper = np.where(friend, priority, -1).argmax(1)
    can = friend.any(1)
    risk = (edge[row, :, helper] * others).max(1) * can
    near = (adjacent[row, :, helper] * others).max(1) * can
    danger = (pressure * others).max(1)
    behind = np.c_[
        risk, near, risk * aim[row, helper], cost[row, helper] * can, danger, (edge[row, :, j] * others).max(1)
    ]
    level = np.c_[
        count == 1,
        away == 1,
        (count - away) / (count + away),
        equal,
        np.minimum(count, away),
        (cost * own).sum(1) / count - (cost * rival).sum(1) / away,
    ]
    diffuse = np.c_[summary(friend, pressure), summary(others, pressure)]
    extras = np.c_[behind, diffuse, level]
    clear = (g[:, :, :, 1] > 0) & (g[:, :, :, 2] == 0) & (pos[:, :, 14, None] <= 0)

    def alternatives(angles):
        state = pos.copy()
        state[:, :, 3:5] = angles
        visible = frame(state, state[:, :, 10] > 0)[1] & clear
        score = np.exp(-degrees(state) / 15) * visible * (0.4 + 0.6 * armed[:, :, None])
        threats = (score * opposite).max(1)
        risk0 = (score[row, :, helper] * others).max(1) * can
        return np.c_[
            risk0,
            near,
            risk0 * score[row, helper, threat],
            cost[row, helper] * can,
            (threats * others).max(1),
            (score[row, :, j] * others).max(1),
            summary(friend, threats),
            summary(others, threats),
            level,
        ]

    np.testing.assert_allclose(alternatives(pos[:, :, 3:5]), extras, atol=1e-6)
    variants = dict(
        level=level,
        ranges=extras[:, [1, 3, 8, 13, 16, 17, 18, 19, 20, 21]],
        turn=alternatives(pos[row[:, None], rotate(live), 3:5]),
        earlier=alternatives(lag),
    )
    x["variants"] = variants
    # Moderators centered at practical values with fixed scales.
    effect = np.c_[
        risk, away == 1, count <= 2, equal, x["expo"], cost[row, threat] - 0.75, (pressure * others).sum(1).clip(0, 1)
    ]
    x.update(
        extras=extras,
        effect=effect,
        intercept=intercept,
        margin=margin,
        filled=filled,
        risk=risk,
        helper=order[row, helper],
        traded=traded,
        lost=helper_loss,
    )
    print(
        "overall,intercept,filled,helper lost,traded",
        n,
        intercept.sum(),
        filled.sum(),
        helper_loss.sum(),
        traded.sum(),
        flush=True,
    )
    return z, x


def forecast(z, x, s):
    y = x["target"]["win"]
    a = x["a"]
    hit = x["intercept"]
    m = x["margin"]
    n = len(y)
    on = x["can"]
    scores = {label: {} for label in ("intervene", "win", "filled", "margin")}
    effect = x["effect"]
    visited = np.zeros(n)
    for tr, te in zip(*v.splits(z["d"], z["t"], s), strict=True):
        u, w = tr[a], te[a]
        assert not (u & w).any()
        visited[w] += 1

        def keep(label, name, p, w=w):
            if name not in scores[label]:
                scores[label][name] = np.zeros((n, *p.shape[1:]))
            scores[label][name][w] = p

        core = np.c_[v.intercept(v.design(x["raw"], u)), 0.6 * v.design(x["primary"], u)]
        angle = {name: 0.6 * v.design(val, u) for name, val in x["support"].items()}
        before = np.c_[core, angle["preempt"]]
        extra = 0.5 * v.design(x["extras"], u)
        direct = np.c_[before, extra]
        keep("win", "before", expit(before[w] @ v.fit(before[u], y[u], 125)))
        keep("win", "direct", expit(direct[w] @ v.fit(direct[u], y[u], 125)))
        for key, alt in x["variants"].items():
            test = np.c_[before, 0.5 * v.design(alt, u)]
            keep("win", key, expit(test[w] @ v.fit(test[u], y[u], 125)))
        valid = u & on
        path = {}
        for name, term in angle.items():
            f = np.c_[core, term]
            # Stronger price model has direct pressure; intervention ablations
            # must not get fresh teammate geometry via that feature block.
            path[name] = expit(f[w] @ v.fit(f[valid], hit[valid].astype(float), 125)) * on[w]
            keep("intervene", name, path[name])
        keep("filled", "direct", expit(direct[w] @ v.fit(direct[valid], x["filled"][valid].astype(float), 125)) * on[w])
        # For margin, predict any unequal exchange and its direction.
        np.eye(3)[m + 1]
        mix = np.stack([1 - path["preempt"], path["preempt"]], 1)
        branch = np.c_[5 * np.ones(n), 2 * effect]
        joint = np.c_[direct, hit[:, None] * branch]
        law = {}
        for key, model in [("margin", direct), ("compound", joint)]:
            move = v.fit(model[u], (m[u] != 0).astype(float), 125)
            ok = u & (m != 0)
            gain = v.fit(model[ok], (m[ok] > 0).astype(float), 125)

            def scenario(beta, model=model, direct=direct, w=w, branch=branch):
                index = direct.shape[1]
                base = direct[w] @ beta[:index]
                after = base if len(beta) == index else base + branch[w] @ beta[index:]
                return expit(np.stack([base, after], 1))

            q, h = scenario(move), scenario(gain)
            law[key] = np.stack([q * (1 - h), 1 - q, q * h], 2)
            keep("margin", key, (mix[:, :, None] * law[key]).sum(1))
            keep("filled", key, path["preempt"] * law[key][:, 1, 2])
        keep("filled", "wrong", path["rotated"] * law["compound"][:, 1, 2])
        keep("filled", "lag", path["stale"] * law["compound"][:, 1, 2])
        k = direct.shape[1]
        for key in ["simple", "fixed", "compound", "margin"]:
            # Six states indexed by intervention, then loss / flat / gain.
            # Interactions alter the price of intervention and size of a swing.
            def price(i, b, key=key, branch=branch, effect=effect):
                terms = []
                if key != "margin":
                    terms.extend([i[:, None] * branch[:, :1]] if key == "fixed" else [i[:, None] * branch])
                if key != "simple":
                    terms.extend([5 * (b < 0), 5 * (b > 0), 2 * b[:, None] * effect[:, 1:4]])
                    if key == "compound":
                        terms.extend([3 * i * (b > 0), 3 * i * (b < 0)])
                return np.column_stack(terms)

            obs = price(hit, m)
            beta = v.fit(np.c_[direct[u], obs[u]], y[u], 125)
            base = direct[w] @ beta[:k]
            keep("win", "observed_" + key, expit(base + obs[w] @ beta[k:]))
            values = np.zeros((w.sum(), 2, 3))
            for i in range(2):
                for j in range(3):
                    t = price(np.full(n, i), np.full(n, j - 1))
                    values[:, i, j] = expit(base + t[w] @ beta[k:])
            marginal = law["margin" if key == "margin" else "compound"]
            prior = (values * marginal).sum(2)
            keep("win", key, (mix * prior).sum(1))
            if key == "compound":
                for name, prob in path.items():
                    if name != "preempt":
                        keep("win", name, prior[:, 0] * (1 - prob) + prior[:, 1] * prob)
                keep("win", "known_intervention", prior[np.arange(w.sum()), hit[w].astype(int)])
                keep("win", "shift", prior[:, 1] - prior[:, 0])
                keep("win", "within", (marginal[:, 0] * (values[:, 1] - values[:, 0])).sum(1))
    assert np.all(visited == 1)
    return scores


def main():
    z, x = bank()
    n = len(x["a"])
    row = np.arange(n)
    first = v.first(x["r"], x["tick"], -row)
    hit = x["intercept"]
    groups = dict(
        all=row,
        first=first,
        risk=row[(x["risk"] > 0.15) & x["can"]],
        safer=row[(x["risk"] <= 0.15) & x["can"]],
        equal=row[x["samecount"]],
        wounded=row[x["hp"] <= 0.3],
    )
    output = []
    labels = dict(win=x["target"]["win"], intervene=hit, margin=np.eye(3)[x["margin"] + 1], filled=x["filled"])
    for s in SPLIT:
        scores = forecast(z, x, s)
        signal = scores["filled"]["compound"]
        okay = row[signal >= 0.4]
        calls = okay[v.first(x["r"][okay], x["tick"][okay], signal[okay])]
        for scope, b in dict(**groups, call40=calls).items():
            if s != "strict" and scope not in ("all", "first", "call40"):
                continue
            if not len(b):
                continue
            ci = boot(x, b)
            for task, variants in scores.items():
                if scope == "call40" and task != "filled":
                    continue
                truth = labels[task][b]
                comparisons = {
                    "win": [
                        ("before", "level"),
                        ("level", "ranges"),
                        ("level", "direct"),
                        ("ranges", "direct"),
                        ("turn", "direct"),
                        ("earlier", "direct"),
                        ("before", "direct"),
                        ("direct", "simple"),
                        ("direct", "compound"),
                        ("margin", "compound"),
                        ("fixed", "compound"),
                        ("simple", "compound"),
                        ("direct", "margin"),
                        ("rotated", "compound"),
                        ("stale", "compound"),
                        ("direct", "known_intervention"),
                        ("observed_margin", "observed_compound"),
                        ("observed_fixed", "observed_compound"),
                    ],
                    "margin": [("margin", "compound")],
                    "intervene": [("rotated", "preempt"), ("stale", "preempt")],
                    "filled": [
                        ("direct", "compound"),
                        ("margin", "compound"),
                        ("wrong", "compound"),
                        ("lag", "compound"),
                    ],
                }[task]
                for ref, name in comparisons:
                    p, q = variants[name][b], variants[ref][b]

                    def error(p, truth=truth):
                        return ((p - truth) ** 2).reshape(len(p), -1).sum(1)

                    loss = error(p)
                    base = error(q)
                    stats = dict(
                        split=s,
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(b),
                        rounds=np.unique(x["r"][b]).size,
                        obs=truth.mean(),
                        mean=p.mean(),
                        brier=loss.mean(),
                        base=base.mean(),
                        **ci(base - loss),
                    )
                    if task == "win" and name == "compound" and ref == "direct":
                        got = b[hit[b]]
                        stats.update(
                            interventions=len(got),
                            net_gain=(x["margin"][got] > 0).sum(),
                            helper_lost=x["lost"][got].sum(),
                            trades=x["traded"][got].sum(),
                            won=truth[hit[b]].sum(),
                            shift=variants["shift"][b][x["can"][b]].mean(),
                            within=variants["within"][b][x["can"][b]].mean(),
                        )
                    if task == "filled" and scope == "call40":
                        stats.update(
                            net_gain=truth.sum(),
                            delayed=(truth & (x["opp"][b] >= 32)).sum(),
                            lead64=(truth & (x["opp"][b] >= 64)).sum(),
                        )
                    output.append(stats)
        print(
            s,
            [
                (i["task"], i["model"], round(float(i["gain"]), 6))
                for i in output
                if i["split"] == s and i["scope"] == "all" and i["ref"] == "direct"
            ],
            flush=True,
        )
        if s == "strict":
            p = scores["filled"]["compound"]
            for group in [x["filled"], x["traded"]]:
                g = row[group & (x["opp"] >= 32)]
                if not len(g):
                    continue
                i = g[p[g].argmax()]
                print(
                    "example",
                    x["d"].iloc[x["r"][i]][["series", "demo", "round"]].to_dict(),
                    x["tick"][i],
                    x["who"][i],
                    x["hp"][i],
                    x["helper"][i],
                    x["ally"][i],
                    x["top"][i],
                    x["opp"][i],
                    x["margin"][i],
                    x["traded"][i],
                    p[i],
                    scores["intervene"]["preempt"][i],
                    x["target"]["win"][i],
                    flush=True,
                )
    pd.DataFrame(output).to_csv(OUT / "spodumenevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
