"""Opening-site occupancy under competing routes, development only.

Clock at 10 seconds, prior rounds from the same demo update an online
diagnostic only after their labels become available. The actor assignment
is a position proxy. Neither intent nor perception is observed. All round
offsets are exploratory with unadjusted series intervals. To keep aggregate
output compact, report the complete sweep for strict clock and selected
mechanism contrasts for other refits and map omissions. Private archives
retain the entire sweep in probability differences relative to BOTH.
"""

import numpy as np
import pandas as pd
from birchstart16 import logit, sample
from cedarstart16 import build, horizons, stats
from history16 import OUT, development
from larchearly16 import LINK
from scipy.special import expit
from scipy.special import logit as odds
from zephyrstart16 import backup


def observed(z):
    d, h = development()[:2]
    r = z["r"]
    with np.load(OUT / "arborstart-routes-local.npz") as q:
        a = np.searchsorted(q["r"], r)
        np.testing.assert_array_equal(q["r"][a], r)
        np.testing.assert_array_equal(q["r"][a + 1], r + 1)
        distance = np.concatenate([q["dist"][a, 1:], q["dist"][a + 1, 1:]], axis=1)
    g = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    second = g[r] == g[r + 2]
    alive = np.concatenate(
        [h[r + 1, -10:, :, 5] > 0, (h[np.where(second, r + 2, r), -10:, :, 5] > 0) & second[:, None, None]], axis=1
    )
    inside = (distance <= 650) & alive[:, :, None, :]
    held = (inside.sum(1) >= 16) & inside[:, -1]
    row = np.arange(len(r))
    order = np.stack([z["focus"], 1 - z["focus"]], 1)
    held = held[row[:, None], order]
    np.testing.assert_array_equal(held[:, 0], z["by_actor"]["stable"])
    # First future sampled approach by attackers. Landmark observations
    # only, including end and unsampled intervals as no new evidence.
    idx = pd.MultiIndex.from_arrays([g, d.seconds.to_numpy()])
    future = np.stack(
        [idx.get_indexer(pd.MultiIndex.from_arrays([g[r], np.full(len(r), sec)])) for sec in range(15, 46, 5)], 1
    )
    with np.load(OUT / "pressgrid-local.npz") as q:
        dist = q["dist"][future, :, -1, :5, 0]
        live = q["live"][future, :5] & (future[:, :, None] >= 0)
        carrier = q["carrier"][future, :5] & live
    near = (dist <= 650) & live[:, :, None]

    def target(p):
        when = np.where(p, np.arange(p.shape[1])[None, :, None], 99).min(1)[row[:, None], order]
        return (when < when[:, ::-1]).astype(float)

    z.update(held=held, arrival=target(near.any(3)), c4=target((near & carrier[:, :, None]).any(3)))
    z["both"] = held[:, :, 5:].any(2).all(1)
    z["both_slots"] = np.any(held[:, 0, 5:, None] & held[:, 1, None, 5:] & ~np.eye(5, dtype=bool), axis=(1, 2))


def design(z):
    r = z["r"]
    row = np.arange(len(r))
    with np.load(OUT / "oakgrid-local.npz") as q:
        z["focus"] = q["focus"][np.searchsorted(q["r"], r)]
    with np.load(OUT / "pressgrid-local.npz") as w:
        holder = w["carrier"][r]
    with np.load(OUT / "wakeroute-local.npz") as w:
        router = w["dist"][np.searchsorted(w["r"], r)]
    geo = build(z)
    z["geo"] = geo
    observed(z)
    off = 1 - z["focus"]
    alt = horizons({**z, "focus": off}, OUT / "aspenstart-away-local.npz")
    source = horizons(z)
    blocks = {}
    choices = []
    h = z["h"]
    live = z["live"]
    for k, site in enumerate([z["focus"], off]):
        area = router[row, site]
        away = router[row, 1 - site]
        center = np.exp(-area[:, -1] / 850) * live
        other = np.exp(-away[:, -1] / 850) * live
        start = z["start"] if k == 0 else z["alt0"]
        alt0 = z["alt0"] if k == 0 else z["start"]
        at = (start[:, -1] <= 650) & live
        previous = np.exp(-area[:, 0] / 850) * live
        adv = center - previous
        shift = other - np.exp(-away[:, 0] / 850) * live
        hx = np.exp(-start / 850) * live[:, None]

        def pack(*vals, live=live):
            return np.stack([np.where(live, a, 0) for a in vals], 2).astype(float)

        body = z["models"]["body"].copy()
        body[:, :, :8] = pack(
            area[:, -1] / 1000,
            away[:, -1] / 1000,
            center,
            other,
            start[:, -1] / 1000,
            at,
            np.tanh((start[:, -1] - 650) / 100),
            np.tanh((area[:, -1] - 650) / 150),
        )
        body[:, :, 13:15] = pack(start[:, 0] / 2000, alt0[:, 0] / 2000)
        body[:, :, 18:] = pack(
            backup(center), backup(other), (center * holder).sum(1)[:, None], (center * z["T"]).sum(1)[:, None]
        )
        recent = center - np.exp(-area[:, -3] / 850) * live
        move = pack(
            adv * 5,
            recent * 8,
            shift * 5,
            ((center - other) - (previous - (other - shift))) * 4,
            z["prior_speed"] / 220,
            z["speed"] / 220 - z["prior_speed"] / 220,
            (adv > 0) & (at | (area[:, -1] <= 650)),
            (hx[:, -1] - hx[:, -5]) * 5,
            hx[:, -1] - hx[:, -9],
            (start[:, 1:] <= 650).sum(1) / 17,
            (start[:, -5] - start[:, -1]) / 400,
            adv * 5 * z["gate"],
        )
        if k == 0:
            np.testing.assert_allclose(np.dstack([body, move]), z["models"]["move"], atol=1e-5)
        # Destination summaries and four angular weightings from Cedar.
        a = geo[row, 1, site]
        exits = a[:, :, 6:10] - a[:, :, 2:6]
        probe = np.dstack([a[:, :, [0, 1, 3, 5, 16]], exits, a[:, :, 15], exits[:, :, 3] * z["speed"] / 225])
        path = (source, alt)[k]
        chase = np.dstack([path[:, :, :, j, 0] for j in (3, 2, 1, 5)])
        speed = np.linalg.norm(h[:, -1, :, :3] - h[:, -2, :, :3], axis=2).clip(max=125) / 125
        fast = np.dstack([speed, speed * center, z["speed"] / 250, speed * at])
        add = np.dstack([probe, chase, chase * at[:, :, None], fast])
        for tag, feat in dict(motion=move, graph=add, wrong=add[row[:, None], z["peer"]]).items():
            blocks.setdefault(tag, []).append(np.dstack([body, feat]))

        def team(a, holder=holder, live=live):
            v = a[:, :5]
            return np.c_[v.max(1), v.sum(1), (a * holder).sum(1), (a[:, 5:] * live[:, 5:]).sum(1), a[:, 5:].max(1)]

        choices.append(
            dict(
                current=np.c_[team(center), team(other), team(hx[:, 0]), holder.any(1)],
                move=np.c_[team(adv), team(shift), team(recent)],
                yaw=np.c_[team(a[:, :, 14] * live), team(a[:, :, 4] * live), team(a[:, :, 8] * live)],
                stale=np.c_[
                    team(geo[row, 0, site, :, 14] * live),
                    team(geo[row, 0, site, :, 4] * live),
                    team(geo[row, 0, site, :, 8] * live),
                ],
            )
        )
    z["choice"] = {k: np.stack([c[k] for c in choices], 1) for k in choices[0]}
    return {k: np.stack(v, 1) for k, v in blocks.items()}


def train(z, x, s):
    tr, te = z["folds"][s]
    use = te.any(0)
    n = len(z["r"])
    i, j, g = np.where(np.broadcast_to(z["ct"][:, None], (n, 2, 10)))
    y = z["held"][i, j, g].astype(float)
    p = {}
    for name, block in x.items():
        a = block[i, j, g]
        score = np.zeros_like(z["held"], float)
        for train, test in zip(tr, te, strict=True):
            b = test[i]
            if b.any():
                score[i[b], j[b], g[b]] = logit(a, y, train[i], b).clip(0.001, 0.999)
        p[name] = score[use]
    cov = z["choice"]
    for task in ("arrival", "c4"):
        for name, tags in dict(
            body=["current"], move=["current", "move"], yaw=["current", "move", "yaw"], lag=["current", "move", "stale"]
        ).items():
            m = np.concatenate([cov[t] for t in tags], axis=2).reshape(2 * n, -1)
            labels = z[task].reshape(-1)
            q = np.full(2 * n, np.nan)
            for train, test in zip(tr, te, strict=True):
                if test.any():
                    q[test.repeat(2)] = logit(m, labels, train.repeat(2), test.repeat(2))
            p[task + "_" + name] = q.reshape(n, 2)[use]
    np.savez(OUT / f"aspenstart-fit-{s}-local.npz", r=z["r"][use], **p)
    print(s, flush=True)
    return p


def read(z, s):
    with np.load(OUT / f"aspenstart-fit-{s}-local.npz") as w:
        return dict(w)


def compare(z, s, p, rows):
    use = z["folds"][s][1].any(0)
    f = z["f"][use].reset_index(drop=True)
    y = z["held"][use]
    ii, j = np.where(z["ct"][use])
    with np.load(OUT / f"cedarstart-{s}-local.npz") as w:
        np.testing.assert_array_equal(z["r"][use], w["r"])
        p["cedar"] = w["graph"]
        p["prior"] = w["move"]
    for a, scope in enumerate(("focus", "alternate")):
        models = {k: p[k][ii, a, j] for k in ["motion", "graph", "wrong"]}
        if not a:
            models.update(single=p["cedar"][ii, j], prior=p["prior"][ii, j])
            stats(f.iloc[ii], models, "single", ["graph"], y[ii, a, j], scope, s, rows)
        for ref in ["motion", "wrong"]:
            stats(f.iloc[ii], models, ref, ["graph"], y[ii, a, j], scope, s, rows)
        for task in ("arrival", "c4"):
            c = {name: p[task + "_" + name][:, a] for name in ["body", "move", "yaw", "lag"]}
            stats(f, c, "body", ["move", "yaw"], z[task][use, a], scope, s, rows, task)
            stats(f, c, "lag", ["yaw"], z[task][use, a], scope, s, rows, task)
    models = {k: paired(p[k]) for k in ("motion", "graph", "wrong")}
    for ref in ("motion", "wrong"):
        stats(f, models, ref, ["graph"], z["both_slots"][use], "dual", s, rows, "joint")


def paired(q):
    # Distinct CTs assigned exclusively to one site or neither. Include
    # uncertainty in both sites under independent player assignments.
    q = q / q.sum(1, keepdims=True).clip(min=1)
    empty = (1 - q).prod(2)
    return (1 - empty.sum(1) + (1 - q.sum(1)).prod(1)).clip(0, 1)


def rule(z, p, use):
    graph = p["graph"]
    motion = p["motion"]
    q = graph.sum(2)
    b = motion.sum(2)
    count = q - b
    focus = count[:, 0]
    alt = count[:, 1]
    corrected = (p["cedar"] - p["prior"]).sum(1)
    cover = (1 - motion).prod(2) - (1 - graph).prod(2)
    both = paired(graph) - paired(motion)
    pair_wrong = paired(p["wrong"]) - paired(motion)
    out = dict(
        alternate=alt,
        other=cover[:, 1],
        T_only=-alt,
        alternate_wrong=(p["wrong"] - motion).sum(2)[:, 1],
        both=both,
        reverse=-both,
        dual_wrong=pair_wrong,
        focus=focus,
        occupy=cover[:, 0],
        replace=focus - corrected,
        minimum=q.min(1) - b.min(1),
        focus_x=both - cover[:, 0],
        exclusive=cover.sum(1) - both,
        split=cover.sum(1) - 2 * both,
        hardest=cover[:, 1] - cover[:, 0],
        count_gap=alt - focus,
        no_second=cover[:, 0] - both,
        other_only=cover[:, 1] - both,
        other_rich=alt - cover[:, 1],
        overlap=focus - cover[:, 0],
        net=focus + alt,
        once=count.sum(1) - cover.sum(1),
        depth=focus + alt - both,
    )

    # Distinguish a spare defender whose primary route may be reassigned.
    # Marginal contribution from a slot, multiplied by predicted probability
    # that no other teammate provides the same coverage.
    def surplus(a):
        free = np.eye(10, dtype=bool)[None, None, :, :]
        peers = np.where(free, 1, 1 - a[:, :, None]).prod(3)
        return (a * peers).sum(2)

    solo = surplus(graph) - surplus(motion)
    out.update(
        exactly=solo[:, 0],
        single_alt=solo[:, 1],
        stack=cover[:, 0] - solo[:, 0],
        extra=cover[:, 1] - solo[:, 1],
        stack_total=(cover - solo).sum(1),
    )
    for target in ("arrival", "c4"):
        t = p[target + "_yaw"]
        old = p[target + "_body"]
        moved = p[target + "_move"]
        stale = p[target + "_lag"]
        assigned = t / t.sum(1, keepdims=True).clip(min=1e-6)
        for label, weight in dict(yaw=t, fraction=assigned, body=old, wrong=t[:, ::-1], lag=stale).items():
            out[target + "_cost_" + label] = (weight * count).sum(1)
            out[target + "_presence_" + label] = (weight * cover).sum(1)
        full = (1 - graph).prod(2)
        for label, baseline in dict(base=old, early=stale, move=moved).items():
            surprise = t - baseline
            out[target + "_visit_" + label] = -surprise.sum(1)
            out[target + "_empty_" + label] = -(surprise * full).sum(1)
            out[target + "_guard_" + label] = (surprise * (1 - full)).sum(1)
        out[target + "_mix"] = (assigned * count).sum(1) - corrected
        out[target + "_race"] = (old * (1 - motion).prod(2) - t * full).sum(1)
        out[target + "_against"] = (t * (q - q[:, ::-1])).sum(1)
        out[target + "_which"] = (p[target + "_yaw"] - p[target + "_move"])[:, 1]
    return {k: -0.1 * v for k, v in out.items()}


def evaluate(z, p, s, rows):
    use = z["folds"][s][1].any(0)
    f = z["f"][use].reset_index(drop=True)
    r = z["r"][use]
    y = f.win.to_numpy()
    terms = rule(z, p, use)
    terms.update(attribution(z, p, use))
    terms.update(history(z, p, s, use, rows))
    terms.update(price(z, p, use))
    terms.update(payoff(z, p, s, use, rows))
    for policy in ("clock", "review"):
        with np.load(OUT / f"cedarblend-{s}-{policy}-local.npz") as w:
            i = np.searchsorted(w["r"], r)
            np.testing.assert_array_equal(w["r"][i], r)
            base = w["both"][i]
        with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as w:
            flow = w["relay_none"][i] @ LINK

        def clip(a, flow=flow):
            return a.clip(flow[:, 3], 1 - flow[:, 2])

        estimates = {k: clip(base + v * 4 * base * (1 - base)) for k, v in terms.items()}
        estimates.update({k: clip(base + v) for k, v in online(f, r, p, base, z["focus"][use]).items()})
        estimates["both_base"] = base
        np.savez(
            OUT / f"aspenstart-{s}-{policy}-local.npz",
            r=r,
            both=base,
            **{("pair" if k == "both" else k): v - base for k, v in estimates.items() if k != "both_base"},
        )
        retained = [
            "both",
            "exclusive",
            "exactly",
            "net",
            "occupy",
            "current_advantage",
            "current_near",
            "current_gap",
            "visit_near",
            "all_gear_diff",
            "all_kit",
            "pay_direct",
            "pay_motion",
            "pay_wrong",
            "pay_symmetric",
            "pay_independent",
            "arrival_cost_fraction",
            "online_side",
            "online_slow",
            "online_map",
            "online_team",
            "past_player",
            "past_rotated",
            "past_shared",
            "aim_attack",
            "old_attack",
            "run_attack",
        ]
        stats(
            f,
            estimates,
            "both_base",
            list(estimates)[:-1] if s == "strict" and policy == "clock" else retained,
            y,
            "all",
            s,
            rows,
            policy,
        )
        if s == "strict" and policy == "clock":
            for name, mask in dict(
                no_mirage=f["map"].to_numpy() != "mirage",
                no_ancient=f["map"].to_numpy() != "ancient",
                neither=~f["map"].isin(["mirage", "ancient"]).to_numpy(),
            ).items():
                stats(
                    f[mask],
                    {k: v[mask] for k, v in estimates.items()},
                    "both_base",
                    retained,
                    y[mask],
                    name,
                    s,
                    rows,
                    policy,
                )


def attribution(z, p, use):
    graph = p["graph"]
    motion = p["motion"]
    n = len(graph)
    row = np.arange(n)
    foe = z["nearest"][use]
    ally = z["peer"][use]
    v = z["geo"][use]
    aim = z["focus"][use]
    ct = z["ct"][use]
    live = z["live"][use]
    last = z["h"][use, -1]
    gear = (last[:, :, 7] / 5500).clip(0, 1)
    hp = last[:, :, 5] / 100
    nearest = np.linalg.norm(last[:, :, :3] - last[row[:, None], foe, :3], axis=2)
    ready = z["unit"][use] / 0.16
    g = v[row[:, None], 1, np.stack([aim, 1 - aim], 1)]
    prior = v[row[:, None], 0, np.stack([aim, 1 - aim], 1)]
    sight = g[:, :, :, 14] - g[:, :, :, 4]
    past = prior[:, :, :, 14] - prior[:, :, :, 4]
    progression = g[:, :, :, 8] - g[:, :, :, 4]
    held = graph - motion
    out = {}
    danger = np.exp(-nearest / 1100)
    noise = z["noise"][use]
    price = dict(
        peer=gear[row[:, None], ally],
        kit=gear,
        gear_diff=gear - gear[row[:, None], foe],
        health=hp,
        exposed=danger,
        remote=1 - danger,
        safe=ready,
        close=z["immediate"][use],
        support=z["gate"][use],
        lone=~z["gate"][use],
        occupied=noise,
        quiet=~noise,
        backup=backup(noise),
        hurt=1 - hp,
    )
    for tag, weight in price.items():
        t = (held * weight[:, None]).sum(2)
        out["site_" + tag] = 0.1 * t[:, 0]
        out["rear_" + tag] = 0.1 * t[:, 1]
        out["all_" + tag] = 0.1 * t.sum(1)
    # Signed visitor pressure by site and confirmed carrying state at the pause.
    for tag, signal in dict(aim=sight, old=past, run=progression).items():
        lead = g[:, :, :, :][..., 0] * live[:, None]
        push = np.where(live[:, None], signal, 0)
        front = (push[:, :, :5] * lead[:, :, :5]).sum(2)
        contact = (push[:, :, :5]).sum(2)
        weight = np.prod(1 - graph, axis=2)
        protected = (push * graph).sum(2)
        out[tag + "_attack"] = -0.15 * front.sum(1)
        out[tag + "_forward"] = -0.15 * front[:, 0]
        out[tag + "_contrast"] = 0.15 * (front[:, 1] - front[:, 0])
        out[tag + "_contact"] = -0.05 * contact.sum(1)
        out[tag + "_unmarked"] = -0.08 * (contact * weight).sum(1)
        out[tag + "_defended"] = 0.08 * (contact * (1 - weight)).sum(1)
        out[tag + "_rear"] = 0.08 * protected[:, 1]
        out[tag + "_covered"] = 0.08 * protected.sum(1)
        out[tag + "_flex"] = 0.08 * ((push * (1 - graph) * ct[:, None]).sum((1, 2)))
        out[tag + "_trade"] = 0.08 * (push * held).sum((1, 2))
        # Orientations of CTs with low personal coverage but strong alternatives.
        out[tag + "_relief"] = 0.08 * (push * ct[:, None] * graph[:, ::-1]).sum((1, 2))
    return {k: -v for k, v in out.items()}


def history(z, p, s, use, rows):
    from reefgrid16 import read as roster

    # Past observations only. Across side swaps the defender identity
    # follows the anonymous roster key and geography follows map site.
    r = z["r"][use]
    f = z["f"][use].reset_index(drop=True)
    test = z["folds"][s][1][:, use].argmax(0)
    ids = roster()[r, 5:]
    site = z["focus"][use]
    q = p["graph"][:, :, 5:]
    y = z["held"][use, :, 5:]
    n = len(f)
    priors = np.zeros((n, 2, 5, 3))
    team = np.zeros((n, 2, 5, 3))
    old = np.zeros((n, 2, 5, 3))
    lagged = np.zeros_like(priors)
    surprise = np.zeros((n, 2, 3))
    earlier = np.zeros(n)

    def accumulate(truth):
        for ix in f.groupby(["series", "demo"]).indices.values():
            assert len(np.unique(test[ix])) == 1
            sums = np.zeros((2, 10, 3))
            visitor = np.zeros((2, 3))
            before = sums.copy()
            prior_round = -1
            for count, a in enumerate(ix[np.argsort(f["round"].to_numpy()[ix])]):
                assert f["round"].iloc[a] > prior_round
                prior_round = f["round"].iloc[a]
                order = np.array([site[a], 1 - site[a]])
                id0 = ids[a]
                priors[a] = sums[order][:, id0]
                lagged[a] = before[order][:, id0]
                before = sums.copy()
                team[a] = sums[order].sum(1)[:, None]
                old[a] = team[a] - priors[a].sum(1)[:, None]
                surprise[a] = visitor[order]
                earlier[a] = count
                val = np.stack([truth[a] - q[a], q[a] * (1 - q[a]), np.ones_like(q[a])], 2)
                sums[order[:, None], id0] += val
                estimate = p["arrival_yaw"][a]
                real = z["arrival"][use][a]
                visitor[order] += np.stack([real - estimate, estimate * (1 - estimate), np.ones_like(real)], 1)

    accumulate(y)
    prev = priors.copy()
    last = f["round"].to_numpy() == f.groupby(["series", "demo"])["round"].transform("max").to_numpy()
    accumulate(y ^ last[:, None, None])
    np.testing.assert_array_equal(prev, priors)
    assert not np.any(priors[f["round"].to_numpy() == 1])

    def change(v, k):
        return v[..., 0] / (v[..., 1] + k)

    same = priors.sum(2, keepdims=True)
    previous = dict(
        stale=change(lagged, 1.5),
        away=change(priors[:, ::-1], 1.5),
        player=change(priors, 1.5),
        loose=change(priors, 0.5),
        rotated=np.roll(change(priors, 1.5), 1, 2),
        current=change(same, 5),
        team=change(team, 5),
        switched=change(old, 5),
        wrong=change(team[:, ::-1], 5),
        reverse=-change(team, 5),
        shared=change(team, 10) + change(priors, 3),
        both=change(team.sum(1, keepdims=True), 10),
    )
    mask = z["ct"][use, 5:]
    preds = {name: np.where(mask[:, None], expit(odds(q.clip(0.001, 0.999)) + x), 0) for name, x in previous.items()}
    i, j = np.where(mask)
    for k, tag in enumerate(["focus", "alternate"]):
        estimates = {key: v[i, k, j] for key, v in preds.items()}
        estimates["prior"] = q[i, k, j]
        stats(f.iloc[i], estimates, "prior", list(previous), y[i, k, j], tag, s, rows, "past")
        stats(f.iloc[i], estimates, "rotated", ["player"], y[i, k, j], tag, s, rows, "past")
    # Report role assignment, both-site overlap and nomination calibration.
    active = dict(raw=q, **preds)
    both = {k: paired(v) for k, v in active.items()}
    stats(
        f,
        both,
        "raw",
        ["player", "shared", "rotated", "current", "team"],
        z["both_slots"][use],
        "dual",
        s,
        rows,
        "past_pair",
    )
    for tag, candidate in active.items():
        if tag not in ("raw", "player", "shared", "rotated", "team"):
            continue
        p0 = candidate[:, 0].max(1)
        slot = candidate[:, 0].argmax(1)
        target = y[np.arange(n), 0, slot]
        for threshold in (0.6, 0.8):
            sel = p0 >= threshold
            if not sel.any():
                continue
            rows.append(
                dict(
                    mode="nomination",
                    scope=str(threshold),
                    split=s,
                    ref="max",
                    model=tag,
                    n=sel.sum(),
                    events=target[sel].sum(),
                    observed=target[sel].mean(),
                    predicted=p0[sel].mean(),
                )
            )
    if s == "strict":
        for name, mask in dict(
            no_mirage=f["map"].to_numpy() != "mirage",
            no_ancient=f["map"].to_numpy() != "ancient",
            neither=~f["map"].isin(["mirage", "ancient"]).to_numpy(),
            early=earlier < 5,
            late=earlier >= 5,
        ).items():
            a = i[mask[i]]
            b = j[mask[i]]
            values = {k: v[a, 0, b] for k, v in active.items()}
            stats(
                f.iloc[a],
                values,
                "raw",
                ["player", "shared", "rotated", "current", "team"],
                y[a, 0, b],
                name,
                s,
                rows,
                "past",
            )
            stats(f.iloc[a], values, "rotated", ["player"], y[a, 0, b], name, s, rows, "past")
            stats(f.iloc[a], values, "current", ["player"], y[a, 0, b], name, s, rows, "past")
    np.savez(OUT / f"aspenstart-history-{s}-local.npz", r=r, focus=site, history=earlier, actual=y, **active)
    costs = {}
    for name, v in preds.items():
        difference = (v - q).sum(2)
        costs["past_" + name] = -0.10 * difference[:, 0]
        costs["two_" + name] = -0.06 * difference.sum(1)
    costs["adapt_visitor"] = 0.05 * change(surprise, 3)[:, 0]
    costs["adapt_other"] = 0.05 * change(surprise, 3)[:, 1]
    return costs


def price(z, p, use):
    q = p["graph"]
    current = z["equip"][use] / 5000
    live = z["live"][use]
    score = z["h"][use, -1, :, 5] / 100
    value = (0.85 * current.clip(0, 1) + 0.15 * score) * live
    foe = z["nearest"][use]
    peer = z["peer"][use]
    row = np.arange(len(q))
    t = value[:, :5]
    ct = value[:, 5:]
    tmean = t.sum(1) / live[:, :5].sum(1).clip(1)
    diff = value - value[row[:, None], foe]
    avg = value - tmean[:, None]
    rival = value[row[:, None], peer] - value[row[:, None], foe]
    trap = np.tanh(2 * diff)
    out = {}
    for name, delta in dict(visit=q - p["motion"], change=q - p["wrong"], current=q).items():
        summed = delta.sum(1)
        for tag, v in dict(
            near=diff,
            average=avg,
            peer=rival,
            robust=trap,
            gap=(ct.mean(1) - t.mean(1))[:, None],
            disadvantage=diff.clip(max=0),
            advantage=diff.clip(min=0),
        ).items():
            out[name + "_" + tag] = -0.08 * (summed * v).sum(1)
            out[name + "_" + tag + "_first"] = -0.08 * (delta[:, 0] * v).sum(1)
        for tag, v in dict(lead=diff, avg=avg, alt=rival).items():
            new = (summed * v).sum(1)
            out[name + "_scale_" + tag] = -0.16 * new
    return out


def online(frame, r, p, base, site):
    from reefgrid16 import read as roster

    order = roster()[r]
    team = order[:, 0] // 5
    assert ((order[:, :5] // 5) == team[:, None]).all()
    history = []
    y = frame.win.to_numpy()
    score = p["graph"].sum(2)
    pressure = paired(p["graph"])
    hit = p["arrival_yaw"][:, 0]
    for ix in frame.groupby(["series", "demo"]).indices.values():
        order = ix[np.argsort(frame["round"].to_numpy()[ix])]
        assert (np.diff(frame["round"].to_numpy()[order]) > 0).all()
        history.extend((a, b) for j, a in enumerate(order) for b in order[:j])
    i, j = np.array(history).T
    assert (frame["round"].to_numpy()[i] > frame["round"].to_numpy()[j]).all()
    same = team[i] == team[j]
    own = site[i] == site[j]
    delta = np.abs(pressure[i] - pressure[j])
    distance = np.abs(score[i] - score[j]).sum(1)
    advance = abs(hit[i] - hit[j])
    carry = np.exp(-distance)
    focus = np.exp(-delta * 5)
    close = np.exp(-advance * 6)
    reverse = 2 * same - 1

    def update(y):
        # One Bayesian-score step for a logistic intercept. Each policy
        # uses its own earlier predictions, never the current result.
        out = {}
        for tag, weight, scale in [
            ("side", same, 5),
            ("map", np.ones(len(i)), 5),
            ("team", reverse, 5),
            ("across", ~same, 5),
            ("same", same * own, 3),
            ("away", same * ~own, 3),
            ("match", carry * same, 3),
            ("role", focus * same, 3),
            ("approach", close * same, 3),
            ("team_role", reverse * focus, 3),
            ("map_role", focus, 3),
            ("team_target", reverse * own, 3),
            ("map_target", own, 3),
            ("team_match", reverse * carry, 3),
            ("map_match", carry, 3),
            ("recent", same * 0.7 ** (frame["round"].to_numpy()[i] - frame["round"].to_numpy()[j] - 1), 3),
            ("slow", same, 10),
            ("fast", same, 2.5),
        ]:
            z = np.bincount(i, weight * (y[j] - base[j]), minlength=len(base))
            var = np.bincount(i, abs(weight) * base[j] * (1 - base[j]), minlength=len(base))
            out["online_" + tag] = expit(odds(base.clip(1e-7, 1 - 1e-7)) + z / (scale + var)) - base
        return out

    online = update(y)
    last = frame.groupby(["series", "demo"])["round"].transform("max").to_numpy() == frame["round"].to_numpy()
    other = update(np.where(last, 1 - y, y))
    for k, v in online.items():
        np.testing.assert_array_equal(v, other[k])
    return online


def payoff(z, p, s, use, rows):
    # Only the training fold sees the realized two-site outcome. At
    # inference score each possible configuration before marginalizing.
    f = z["f"][use].reset_index(drop=True)
    a = z["h"][:, -1]
    n = len(a)
    equip = (a[:, :, 7] * z["live"]).reshape(n, 2, 5).sum(2) / 25000
    margin = equip[:, 0] - equip[:, 1]

    ct = z["held"][:, :, 5:].any(2)
    obs = ct[:, 0].astype(int) + 2 * ct[:, 1]
    x = z["choice"]["current"]
    y = z["f"].win.to_numpy().astype(float)
    alive = z["live"].reshape(n, 2, 5).sum(2)
    hp = a[:, :, 5].reshape(n, 2, 5).sum(2) / 500
    state = np.c_[
        equip,
        np.tanh(4 * margin),
        abs(margin),
        alive,
        hp,
        x[:, 0, :5],
        x[:, 0, 10:15],
        z["gate"][:, 5:].sum(1),
        z["immediate"][:, 5:].sum(1),
        z["delta"].sum(1) * 10,
    ]
    base = np.zeros(n)
    branches = np.zeros((n, 4))
    tr, te = z["folds"][s]
    actual = np.eye(4)[obs]
    design = np.c_[state, actual]
    for train, test in zip(tr, te, strict=True):
        if not test.any():
            continue
        base[test] = logit(state, y, train, test)
        # Replicas are excluded from the fit, always.
        k = test.sum()
        scenarios = np.c_[np.repeat(state[test], 4, axis=0), np.tile(np.eye(4), (k, 1))]
        branches[test] = logit(
            np.vstack([design, scenarios]),
            np.r_[y, np.zeros(4 * k)],
            np.r_[train, np.zeros(4 * k, bool)],
            np.r_[np.zeros(n, bool), np.ones(4 * k, bool)],
        ).reshape(k, 4)
    b = branches[use]
    forecasts = dict(direct=base[use])
    for tag in ("motion", "graph", "wrong"):
        q = p[tag]
        q = q / q.sum(1, keepdims=True).clip(min=1)
        occupied = 1 - np.prod(1 - q, axis=2)
        both = paired(q)
        mass = np.c_[1 - occupied.sum(1) + both, occupied - both[:, None], both]
        assert mass.min() > -1e-7 and np.max(abs(mass.sum(1) - 1)) < 1e-7
        forecasts[tag] = (mass * b).sum(1)
        if tag == "graph":
            forecasts["symmetric"] = (mass[:, [0, 2, 1, 3]] * b).sum(1)
            m = occupied.prod(1)
            forecasts["independent"] = (np.c_[1 - occupied.sum(1) + m, occupied - m[:, None], m] * b).sum(1)
    for ref in ("direct", "motion", "wrong", "symmetric", "independent"):
        stats(f, forecasts, ref, ["graph"], y[use], "all", s, rows, "payoff")
    return {"pay_" + tag: forecasts["graph"] - pred for tag, pred in forecasts.items() if tag != "graph"}


def main():
    z = sample()
    x = design(z)
    rows = []
    for s in z["folds"]:
        p = train(z, x, s)
        compare(z, s, p, rows)
        evaluate(z, p, s, rows)
    pd.DataFrame(rows).to_csv(OUT / "aspenstart.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
