"""Jasmine. Value 1024 two-second casualty sets for Iris Cross.

Primary before scoring. Strict T win Brier on all active firearm kill
clocks. Compare Jasmine against Iris Cross on the same held forecasts.
Both average Access with a conditional win probability. Refit the
original count logit exactly inside each training fold. Use it as an
offset for additional conditional prices learned from actual losses in
the same training split only. Held deaths are used solely for diagnosis.
Each clock weights equally. Series bootstrap intervals have fixed
forecasts. Overlapping development refits are not independent replications.

Roster captures asymmetric 2v1 and 1v2 states, remaining margin, phase
and clock pressure, and the vulnerability of a last survivor. Individual
adds within-side centered HP, equipment, current C4, kit, defuse, gun
readiness, recent firing and exposure. Jasmine also captures both
directions of fire on each surviving opposing link. Project positions
and readiness by keeping current values for survivors. No observed
future pose enters those features. These do not establish perception
or whether a player can or will shoot.

When exactly one team would be depleted, use CT elimination as a T
victory and preplant T elimination as a CT victory unless the C4 was
already drawn. This is a heuristic. A handoff, late plant, bomb timer,
simultaneous kill, or interrupted defuse can break these assumptions.
Raw retains the soft price. Swap rotates loss identities among live
teammates but preserves all count probabilities. Product discards
dependence while preserving the same player marginals. Count_product
does that for Cross. Graph holds Jasmine prices fixed and replaces
Cross with Heather Graph. Matched first active kill per round uses
input order for ties. Close is a 1v2 or 2v1 at the actual clock.

Exploratory decomposition after primary scoring. Level adds the change in
the no-further-deaths scenario to every Cross price. Shape applies just
the complementary change from all nonempty scenarios relative to empty.
Adding both changes recovers the Roster adjustment before clipping.
For dependence, subtract an affine approximation from Jasmine using the
empty and single-loss prices. Its mean is invariant with fixed player
marginals. The remaining nonlinear price weighted by the absolute joint
minus product mass gives an upper bound on that clock's blended change.
Busy means predicted probability of at least two losses exceeds 10%.

Deadline adds separate T and CT survivor pressure corrections. Roll the
clock forward two seconds, hold poses still, carry over a current defuse
when the defuser projects to live, estimate fastest CT completion with
remaining kits, and infer dropped C4 location from current inventory or
a past release. Approach to a release uses straight lines. Site access
and defuse use navigation estimates with geometric fallbacks. This can
miss handoffs, movement, early completion and collected kits. Freeze uses
the no-loss objective correction for every branch. Reassign exchanges
the forecast losses of surviving teammates only for the objective terms.
All pricing fits use training casualties only. The same terminal rule
applies here and in Roster. Comparing oracle diagnostics is descriptive.

Further exploratory finish controls after identifying a postplant gain.
In preplant branches keep Roster. For postplant Apply updates both the
Access half and the Roster half with the learned time correction. Access
uses the no-loss correction. Finish additionally replaces the conditional
price when Ts alone are eliminated by a physical estimate of CT ability
to complete, allowing approaches to the last live position of a dead CT
with a kit at plant. Ignore enemy disruption after a wipe, allow two
seconds of travel during the interval but require new defuses after that
interval, and retain elapsed time of current defuses. These assumptions
may miss early defuse, kit changes, movement or deliberate saves.
No_kit ignores retrieval only. Reversed rotates the identity of survivors
only in this physical rule. Product_finish removes joint dependence.
Both teams are observed alive when the price is formed. First_post
restricts to the earliest active gun kill after planting, one per round.
Early_post and Late_post split by 25 elapsed seconds since plant. All case studies
and exploratory differences are descriptive development comparisons.

Oracle scores are diagnostic only. They evaluate identical prices at the
realized loss set, without averaging with Access, to illustrate remaining
value under perfect survival information. They never enter model fits or
forecasts. The oracle is not a guaranteed bound on these fitted models.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from gentianprice16 import (
    ITEM,
    design,
    design_inputs,
    development,
    evaluate,
    features,
    first,
    fit,
    folds,
    intercept,
    law,
)
from heathernet16 import CODE, WEIGHTS
from heatherprice16 import GRID
from heatherscore16 import OUT, SPLITS, STATES, load
from irisscore16 import read
from scipy.special import expit

PAIR = ((1 - STATES[:, :5, None]) * (1 - STATES[:, None, 5:])).reshape(1024, 25)


def blocks(z):
    live = z["live"]
    n = len(live)
    x = z["x"][:, 1].astype(float)
    qty = live.reshape(n, 2, 5).sum(2)
    post = z["plant"]
    # Model residual effects of the projected roster, above the count slope.
    left = np.maximum(qty[:, None] - GRID[None], 0)
    a, b = left.transpose(2, 0, 1)
    direction = np.sign(a - b)
    late = np.exp(-np.maximum(115 - z["seconds"], 0) / 12) * (~post)
    roster = np.stack(
        [
            np.tanh((a - b) / 1.5),
            direction,
            ((a == 2) & (b == 1)) * 1.0 - ((b == 2) & (a == 1)),
            (a == 1) * 1.0,
            (b == 1) * 1.0,
            (a == 1) & (b == 1),
            np.log1p(a) - np.log1p(b),
            direction * post[:, None],
            direction * late[:, None],
            (a + b == 2) * late[:, None],
            (a == 0) * post[:, None],
            (b == 0) * 1.0,
            (a == 0) * 1.0,
            (a == 1) * post[:, None],
            (b == 1) * post[:, None],
        ],
        -1,
    )
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        hand, draw, zone, kit = f["fields"].transpose(2, 0, 1)
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)
    ready = (z["weapon"][:, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    fired = z["packets"][:, :, :, 0].any(2)
    hurt = z["packets"][:, :, :, 3].any(2)
    opp = live[:, :, None] & live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    geo = z["geom"][:, 1]
    sight = geo[..., 3] * opp
    aim = (0.4 * sight + 0.6 * geo[..., 6] * opp) * ready[:, :, None]
    hero = z["i"][:, None] == np.arange(10)
    personal = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 7] / 5000,
            hero,
            hand,
            hand * zone,
            draw * hand,
            hand * late[:, None],
            kit * post[:, None],
            x[:, :, 12],
            ready,
            fired,
            hurt,
            aim.max(1),
            aim.max(2),
        ],
        -1,
    )
    individual = personal * sign[None, :, None] * live[:, :, None]
    means = individual.reshape(n, 2, 5, -1).sum(2) / qty[:, :, None].clip(1)
    individual -= means.repeat(5, axis=1) * live[:, :, None]

    # Degree and angle pressure retained after hypothetical casualties.
    def difference(w):
        return w[:, :5, 5:] - w[:, 5:, :5].transpose(0, 2, 1)

    pair = np.stack(
        [
            difference(aim),
            difference(aim * fired[:, :, None]),
            difference(aim * (x[:, :, 5][:, None, :] < 40)),
            difference(aim * hero[:, :, None]),
            difference(sight),
            difference(aim * hand[:, None, :]),
            difference(aim * post[:, None, None]),
            difference(aim * (aim.sum(1)[:, None, :] > 0.8)),
        ],
        -1,
    ).reshape(n, 25, -1)
    wipe = qty[:, None] == GRID[None]
    force = (wipe[:, :, 0] ^ wipe[:, :, 1]) & (wipe[:, :, 1] | z["locked"][:, None])
    return roster * 2, individual * 3, pair * 2, force, wipe[:, :, 1]


def deadline(z):
    from elderberryvalue16 import history
    from gentianvalue16 import FILE
    from grovegrid16 import routes

    p = z["plant"]
    n = len(p)
    r = np.arange(n)
    with np.load(ITEM) as f:
        fields = f["fields"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        release = f["record"]
    x = z["x"][:, 1].astype(float)
    current = z["live"]
    hand = fields[:, :, 0] & current
    carrying = hand.any(1)
    known = carrying | (release[:, 0] > 0)
    point = np.where(carrying[:, None], x[r, hand.argmax(1), :3], release[:, 5:8])
    idx, bomb, age, used, box, free = history(z, z["dev"])
    z["plant_age"] = np.full(n, -1.0)
    z["plant_age"][idx] = age
    point[idx] = bomb
    dist = np.linalg.norm(x[:, :, :3] - point[:, None], axis=2)
    site = routes(z["dev"], z["r"], np.concatenate([x[:, :, :3], point[:, None]], axis=1)[:, None])[:, 0]
    focus = site[:, -1].argmin(1)
    away = site[r, :10, focus]
    base = site[r, -1, focus]
    base = np.where((fields[:, :, 2] & hand).any(1), 0.0, base)
    side = 1 - STATES[:32, 5:]
    active = current.reshape(n, 2, 5)[:, :, None, :] & side[None, None].astype(bool)
    t = active[:, 0]
    c = active[:, 1]
    time = 115 - z["seconds"] - 2

    def top(live, val):
        return np.where(live, val[:, None, :], 1e4).min(2)

    def mass(live, val, factor=500):
        return (live * np.exp(-val[:, None, :] / factor)).sum(2)

    approach = top(t, dist[:, :5])
    defend = top(c, dist[:, 5:])
    risk = expit((3.2 + (base[:, None] + approach) / 225 - time[:, None]) / 2.0)
    control = mass(t, dist[:, :5])
    press = mass(c, dist[:, 5:])
    pre = (~p & known)[:, None, None]
    tat = (
        np.stack(
            [
                np.exp(-approach / 500),
                risk,
                control,
                mass(t, away[:, :5]),
                (t & hand[:, None, :5]).any(2),
                np.exp(-approach / 300) * np.exp(-base[:, None] / 650),
            ],
            -1,
        )
        * pre
    )
    cat = (
        np.stack(
            [
                np.exp(-defend / 500),
                press,
                mass(c, away[:, 5:]),
                np.exp(-top(c, away[:, 5:]) / 400),
                press * np.exp(-base[:, None] / 650),
            ],
            -1,
        )
        * pre
    )
    with np.load(OUT / "elderberryvalue-grid-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][idx])
        via = f["site"][:, 5:]
    ct = fields[idx, 5:, 3]
    dur = np.where(ct, 5.0, 10.0)
    on = x[idx, 5:, 12] > 0
    arrival = np.where(on, np.maximum(0.0, dur - used[:, 5:] - 2), dur + (via - 55).clip(min=0) / 225)
    slack = 38 - age[:, None] - top(c[idx], arrival)
    tt = np.zeros((n, 32, 3))
    cc = np.zeros((n, 32, 6))
    tt[idx] = np.stack(
        [
            mass(t[idx], dist[idx, :5]),
            np.exp(-top(t[idx], dist[idx, :5]) / 300),
            mass(t[idx], dist[idx, :5]) * (age[:, None] / 40),
        ],
        -1,
    )
    cc[idx] = np.stack(
        [
            np.tanh(slack / 5),
            expit(-slack),
            slack < 0,
            (c[idx] & on[:, None]).any(2),
            (c[idx] & ct[:, None]).any(2),
            mass(c[idx], via),
        ],
        -1,
    )
    # Evaluate physical branch payoff in 32 possible CT survival masks.
    drop = (
        np.linalg.norm(x[idx, 5:, None, :3] - box[:, None, 5:], axis=3)
        + np.linalg.norm(box[:, 5:] - bomb[:, None], axis=2)[:, None]
    )
    catch = np.where(free[:, None, 5:], drop, 1e5).min(2)
    travel = (via - 55).clip(0) / 225
    plain = np.where(on, dur - used[:, 5:], np.maximum(travel, 2) + dur)
    via_kit = np.where(ct | on, plain, 5 + np.maximum((catch - 55) / 225, 2))
    for key, time in [("physical", np.minimum(plain, via_kit)), ("no_kit", plain)]:
        result = np.zeros((n, 32))
        wait = np.where(c[idx], time[:, None], 1e4)
        slack = 40 - age[:, None] - wait.min(2)
        reach = travel[np.arange(len(idx))[:, None], wait.argmin(2)]
        result[idx] = expit((0.35 - slack) / (0.45 + 0.06 * reach))
        z[key] = result
    return 3 * np.concatenate([tat, tt], axis=-1), 3 * np.concatenate([cat, cc], axis=-1)


def panel(z, s, raw, designs, extra):
    i, held = read(z, s, "cross")
    ii, h = read(z, s, "graph")
    np.testing.assert_array_equal(i, ii)
    with np.load(OUT / f"heatherprice-{s}-local.npz") as f:
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        surface = f["surface"]
        access = f["access"]
    qty, individual, pair, force, ct = extra
    r = z["r"]
    y = z["dev"].win.to_numpy(float)
    side = z["sign"]
    won = np.where(side > 0, y[r], 1 - y[r])
    dead = (z["lost"] <= 128) & z["live"]
    real = dead @ WEIGHTS
    count = CODE[real]
    actual = np.einsum("ij,ijk->ik", dead, designs[:, :, :5])
    roster = qty[np.arange(len(r)), count]
    who = np.einsum("ij,ijk->ik", dead, individual)
    edges = np.einsum("ij,ijk->ik", PAIR[real], pair)
    fmat = np.c_[roster, who, edges]
    with np.load(OUT / "islegrid-local.npz") as f:
        train = f[s + "_train"]
        rid = f["r"]
    if s == "strict":
        rid = np.arange(len(y))
        train = folds(z["dev"], rid, s)[0]
    tsite, csite = z["deadlines"]
    idx = np.arange(len(r))
    projection = np.c_[tsite[idx, real // 32], csite[idx, real % 32]]
    forecasts = {}
    seen = np.zeros(len(i))
    for t, u, v in zip(train, z["train"][s], z["test"][s], strict=True):
        target = np.flatnonzero(v[i])
        j = i[target]
        if not len(j):
            continue
        seen[target] += 1
        tr = rid[t]
        np.testing.assert_array_equal(u, np.isin(r, tr))
        sel = u & z["open"]
        fitrows = u & z["active"]
        assert not u[j].any()
        mu = z["regular"][tr].mean(0)
        sd = z["regular"][tr].std(0).clip(0.05)
        xx = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
        prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ fit(xx, y[tr], 100)) * side
        x = intercept(design(raw["access"], sel))
        beta = fit(np.c_[x[fitrows], actual[fitrows]], won[fitrows], 300, prior[fitrows])
        eta = (prior + x @ beta[:-5]) * side
        adjust = (designs[:, :, :5] @ beta[-5:]) * side[:, None]
        average = adjust[j].reshape(len(j), 2, 5).sum(2) / z["live"][j].reshape(len(j), 2, 5).sum(2)
        base = eta[j, None] + average @ GRID.T
        np.testing.assert_allclose(expit(base), surface[target], atol=1e-8)
        offset = eta + (actual @ beta[-5:]) * side
        end = force[np.arange(len(r)), count]
        keep = fitrows & ~end
        d = qty.shape[-1]
        b = individual.shape[-1]

        def coef(n, keep=keep, offset=offset):
            return fit(intercept(fmat[keep, :n]), y[r[keep]], 160, offset[keep])

        w = coef(d)
        stock = base + w[0] + qty[j] @ w[1:]
        wb = fit(intercept(projection[keep]), y[r[keep]], 200, offset[keep] + w[0] + roster[keep] @ w[1:])
        w = coef(d + b)
        named = (base + w[0] + qty[j] @ w[1 : 1 + d])[:, CODE] + (individual[j] @ w[d + 1 :]) @ STATES.T
        w = coef(fmat.shape[1])
        term = (base + w[0] + qty[j] @ w[1 : d + 1])[:, CODE]
        role = individual[j] @ w[d + 1 : d + b + 1]
        fire = pair[j] @ w[d + b + 1 :]
        score = term + role @ STATES.T + fire @ PAIR.T
        peer = rotate(z["live"][j])
        mapping = (peer[:, :5, None] * 5 + peer[:, None, 5:] - 5).reshape(len(j), 25)
        rr = np.arange(len(j))[:, None]
        shifted = term + role[rr, peer] @ STATES.T + fire[rr, mapping] @ PAIR.T
        mask = force[j][:, CODE]
        resp = ct[j][:, CODE]

        def terminal(p, mask=mask, resp=resp):
            return np.where(mask, resp, p)

        p0 = surface[target][:, CODE]
        p1 = terminal(expit(stock[:, CODE]))
        p2 = terminal(expit(named))
        p3 = expit(score)
        p4 = terminal(p3)
        dist = held["dist"][target]
        product = law((dist @ STATES).clip(0, 1))

        def save(key, val, t=target):
            forecasts.setdefault(key, np.full(len(i), np.nan))[t] = val

        def blend(key, p, weights=dist, a=access[target]):
            save(key, (a + (p * weights).sum(1)) * 0.5)

        # Reprice each loss subset by objective pressure of remaining players.
        pivot = 1 + tsite.shape[2]
        ta = tsite[j] @ wb[1:pivot]
        ca = csite[j] @ wb[pivot:]
        order = (np.eye(5)[peer.reshape(-1, 2, 5) % 5] * np.array([16, 8, 4, 2, 1])[None, None, :, None]).sum(2)
        signs = STATES[:32, 5:] @ order.reshape(-1, 5).T
        pos = signs.T.astype(int).reshape(len(j), 2, 32)

        def project(a, b, stock=stock, wb=wb, terminal=terminal):
            return terminal(expit(stock[:, CODE] + wb[0] + (a[:, :, None] + b[:, None, :]).reshape(-1, 1024)))

        objective = project(ta, ca)
        frozen = terminal(expit(stock[:, CODE] + wb[0] + ta[:, :1] + ca[:, :1]))
        reassign = project(ta[rr, pos[:, 0]], ca[rr, pos[:, 1]])
        post = z["plant"][j]
        base_access = access[target]
        odds = np.log(base_access.clip(1e-10) / np.maximum(1 - base_access, 1e-10))
        post_access = expit(odds + wb[0] + ta[:, 0] + ca[:, 0])
        corrected = np.where(post, post_access, base_access)
        fixed = np.where(post[:, None], objective, p1)
        blend("apply", fixed, a=corrected)
        alive = z["live"][j].reshape(-1, 2, 5).sum(2)
        last = post[:, None] & (alive[:, :1] == GRID[None, CODE, 0]) & (alive[:, 1:] > GRID[None, CODE, 1])
        for key, rule in [
            ("finish", z["physical"][j]),
            ("no_kit", z["no_kit"][j]),
            ("reversed", z["physical"][j][rr, pos[:, 1]]),
        ]:
            adjusted = np.where(last, rule[:, np.arange(1024) % 32], fixed)
            blend(key, adjusted, a=corrected)
            if key == "finish":
                blend("product_finish", adjusted, product, corrected)
        blend("deadline", objective)
        blend("freeze", frozen)
        blend("reassign", reassign)
        blend("level_raw", p0 + p1[:, :1] - p0[:, :1])
        blend("cross", p0)
        blend("count_product", p0, product)
        blend("rule", terminal(p0))
        blend("roster", p1)
        blend("individual", p2)
        blend("raw", p3)
        blend("jasmine", p4)
        blend("swap", terminal(expit(shifted)))
        blend("product", p4, product)
        blend("graph", p4, h["dist"][target])
        jj = np.arange(len(j))
        for key, price in [("count", p0), ("rich", p4)]:
            save(key + "_oracle", price[jj, real[j]])
        save("stock_oracle", p1[jj, real[j]])
        # How much can dependence matter when prices barely curve?
        # Residual after removing intercept and each one-loss increment.
        affine = p4[:, :1] + (p4[:, WEIGHTS] - p4[:, :1]) @ STATES.T
        diff = dist - product
        np.testing.assert_allclose((diff * affine).sum(1), 0, atol=1e-6)
        save("residual", (0.5 * np.abs(diff * (p4 - affine))).sum(1))
        save("pairmass", dist[:, STATES.sum(1) >= 2].sum(1))
    np.testing.assert_array_equal(seen, 1)
    assert all(np.isfinite(a).all() for a in forecasts.values())
    forecasts["access"] = access
    forecasts["level"] = forecasts["level_raw"].clip(0, 1)
    forecasts["shape"] = (forecasts["cross"] + forecasts["roster"] - forecasts["level_raw"]).clip(0, 1)
    return i, forecasts


def main():
    z, _ = load()
    d, h = development()[:2]
    z["dev"] = d
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    z["deadlines"] = deadline(z)
    des = features(z)
    extra = blocks(z)
    rows = []
    for s in SPLITS:
        i, bank = panel(z, s, raw, des, extra)
        np.savez(
            OUT / f"jasminevalue-{s}-local.npz",
            idx=i,
            kills=z["kills"][i],
            **{
                key: bank[key]
                for key in [
                    "cross",
                    "finish",
                    "apply",
                    "deadline",
                    "roster",
                    "access",
                    "product_finish",
                    "jasmine",
                    "no_kit",
                    "reversed",
                ]
            },
        )
        n = len(i)
        qty = z["live"][i].reshape(n, 2, 5).sum(2)
        frame = z["frame"].iloc[i].reset_index(drop=True)
        y = frame.win.to_numpy(float)
        affected = abs(bank["jasmine"] - bank["product"])
        groups = dict(
            all=np.arange(n),
            first=first(z["r"][i], z["tick"][i], -i),
            pre=np.flatnonzero(~z["plant"][i]),
            post=np.flatnonzero(z["plant"][i]),
            close=np.flatnonzero((qty.max(1) == 2) & (qty.min(1) == 1)),
            busy=np.flatnonzero(bank["pairmass"] > 0.1),
        )
        for label, k in groups.items():
            pairs = [("cross", "jasmine"), ("product", "jasmine"), ("roster", "jasmine")]
            pairs.extend([("cross", "deadline"), ("roster", "deadline"), ("freeze", "deadline")])
            if label in ("all", "post", "first", "close"):
                pairs.extend(
                    [(a, "finish") for a in ["cross", "apply", "deadline", "product_finish", "no_kit", "reversed"]]
                )
            if label == "all":
                pairs.extend([("cross", "level"), ("cross", "shape"), ("reassign", "deadline")])
                pairs.extend(
                    [(ref, "jasmine") for ref in ["access", "graph", "swap", "individual", "rule", "raw"]]
                    + [("count_product", "cross"), ("cross", "rule"), ("cross", "roster")]
                )
            j = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                label,
                frame.iloc[k].reset_index(drop=True),
                y[k],
                {a: p[k] for a, p in bank.items()},
                pairs,
                np.ones(len(k)),
            )
            if label in ("all", "close", "busy"):
                evaluate(
                    rows,
                    s,
                    "kill",
                    label,
                    frame.iloc[k].reset_index(drop=True),
                    y[k],
                    {a: p[k] for a, p in bank.items()},
                    [("count_oracle", "rich_oracle"), ("stock_oracle", "rich_oracle")],
                    np.ones(len(k)),
                    task="diagnostic",
                )
            for line in rows[j:]:
                line.update(
                    multi_p=bank["pairmass"][k].mean(),
                    mean_dependence=affected[k].mean(),
                    q95_dependence=np.quantile(affected[k], 0.95),
                    mean_cap=bank["residual"][k].mean(),
                    mean_shift=abs(bank["cross"][k] - bank["jasmine"][k]).mean(),
                )
            if label == "all":
                for row in rows[j : j + 3]:
                    print(
                        s,
                        label,
                        row["ref"],
                        *(
                            round(row[a], 7)
                            for a in ("base", "score", "gain", "low", "high", "mean_dependence", "mean_shift")
                        ),
                        flush=True,
                    )
        planted = groups["post"]
        age = z["plant_age"][i[planted]]
        assert (age >= 0).all()
        first_post = planted[first(z["r"][i[planted]], z["tick"][i[planted]], -i[planted])]
        for label, k in dict(first_post=first_post, early_post=planted[age < 25], late_post=planted[age >= 25]).items():
            evaluate(
                rows,
                s,
                "kill",
                label,
                frame.iloc[k].reset_index(drop=True),
                y[k],
                {a: p[k] for a, p in bank.items()},
                [("cross", "finish"), ("apply", "finish")],
                np.ones(len(k)),
            )
        if s == "strict":
            mask = groups["post"]
            for j in mask[np.argsort(-abs(bank["cross"][mask] - bank["finish"][mask]))[:5]]:
                print(
                    "finish",
                    z["kills"][i[j]],
                    frame["map"].iat[j],
                    frame["round"].iat[j],
                    qty[j],
                    y[j],
                    *(round(bank[a][j], 5) for a in ["cross", "deadline", "apply", "finish", "no_kit"]),
                )
            for j in np.argsort(-affected)[:3]:
                print(
                    "case",
                    z["kills"][i[j]],
                    frame["map"].iat[j],
                    frame["round"].iat[j],
                    qty[j],
                    y[j],
                    *(round(bank[a][j], 5) for a in ["cross", "jasmine", "product", "pairmass"]),
                )
    pd.DataFrame(rows).to_csv(OUT / "jasminevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
