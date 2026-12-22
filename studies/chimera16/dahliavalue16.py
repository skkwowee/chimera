"""Dahlia. Forecast T victory at the tick of an opposing firearm kill.

Primary fixed before scoring. Strict development Brier of Path against
Direct among all still ongoing clocks, including after plant. Resource
fits an independent roster/economy prior on ordinary training snapshots.
Stock adjusts it at the kill. Play adds exposure, spacing and preceding
gun/step events. Direct adds exact carried C4, zone and kit status, radar
access, or time and proximity to the already planted bomb. The planter
position is a proxy. No later movement or dead-player forecasts required.

Path models the killer's next gun kill or being killed by an opponent
through tick +128. Here trade means that killer falls to an opponent
first, with no claim of deliberate revenge. Intervening unrelated deaths
are allowed. Condition each side's probability of any loss on that
outcome, then integrate the conditional win prices over all eight
compatible states. Count suppresses the personal terms in those prices.
All future outcomes enter only outer training labels and evaluation.
Rule also enforces an endpoint if only the last CT must die or only the
last T must die without a current plant or drawn C4. Other losses can
occur, so this is a heuristic, not a deterministic game rule. Pred is
half Direct, half Rule. Mix replaces Rule with Path.

Exploratory controls after the primary fit: Phase adds side-oriented
resources, objective status and urgency to Play. Access adds preplant
site geometry or postplant bomb proximity and defuse race. Swap freezes
the Access fit and cycles carrier and defuse kits among living teammates
while keeping the aggregates, item flags and clock fixed. It moves only
the assignments used by the geometry terms.

First takes the earliest eligible kill per round, ties by row. Active
requires the killer and an opponent alive. Equal event weights, series
bootstrap intervals for fixed predictions, overlapping development
panels. Clean removes all player-overlapping demos beyond strict. This
is an offline spectator forecast, not causal or perception evidence.
"""

import numpy as np
import pandas as pd
from camelliacue16 import ground, read
from gapfresh16 import rotate
from scipy.special import expit
from willowfinvalue16 import (
    CACHE,
    OUT,
    ZONE,
    DemoParser,
    common,
    design,
    development,
    evaluate,
    first,
    fit,
    folds,
    intercept,
    objective,
    routes,
    sources,
)

ITEM = OUT / "dahliavalue-items-local.npz"


def items(z):
    rows = z["frame"]
    group = rows.groupby(rows.series.astype(str) + "/" + rows.demo, sort=True).indices
    paths = {k: p for p, k in sources() if k in group}
    assert len(group) == len(paths)
    fields = np.zeros((len(rows), 10, 4), bool)
    for m, (key, ix) in enumerate(group.items()):
        ix = ix[z["remaining"][ix] > 0]
        if not len(ix):
            continue
        start = z["start"][ix]
        tick = z["tick"][ix]
        table = DemoParser(str(paths[key])).parse_ticks(
            ["team_num", "health", "inventory", "active_weapon_name", ZONE, "has_defuser"],
            ticks=np.unique(np.r_[start, tick]).tolist(),
        )
        table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        table["carry"] = table.inventory.apply(lambda a: isinstance(a, list) and "C4 Explosive" in a)
        table["drawn"] = table.active_weapon_name.fillna("").str.lower().isin(["c4 explosive", "c4"])
        for s in np.unique(start):
            f = table.loc[s]
            players = [i for side in [2, 3] for i in sorted(f.index[(f.team_num == side) & (f.health > 0)])]
            assert len(players) == 10
            sub = ix[start == s]
            tab = table.reindex(pd.MultiIndex.from_product([z["tick"][sub], players]))
            np.testing.assert_array_equal(
                tab.health.to_numpy(dtype=float, na_value=0).reshape(-1, 10), z["x"][sub, 1, :, 5]
            )
            fields[sub] = (
                tab[["carry", "drawn", ZONE, "has_defuser"]].to_numpy(dtype=bool, na_value=False).reshape(-1, 10, 4)
            )
        if m % 10 == 0:
            print("parsed", m, flush=True)
    np.savez(ITEM, kills=z["kills"], fields=fields)


def labels(z):
    # Future events here are training and evaluation targets only.
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    death = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    lo, hi = np.searchsorted(death[:, 0], [z["r"], z["r"] + 1])
    loss = np.zeros((len(lo), 2), bool)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        block = death[a:b]
        lag = block[:, 1] - z["tick"][k]
        later = (lag > 0) & (lag <= 128)
        loss[k, block[later, 3] // 5] = True
    row = np.arange(len(lo))
    left = loss[row, z["i"] // 5]
    right = loss[row, 1 - z["i"] // 5]
    contact = z["helper"] >= 0
    trade = contact & z["trade"]
    repeat = contact & ~z["trade"]
    assert left[trade].all() and right[repeat].all()
    return left, right, trade, repeat


def design_inputs(z, d, h):
    n = len(z["r"])
    row = np.arange(n)
    r = z["r"]
    plant_tick = np.full(len(d), np.inf)
    marker = np.zeros((len(d), 3))
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant_tick[f["r"]] = f["tick"]
        marker[f["r"]] = f["bomb"]
    post = z["tick"] >= plant_tick[r]
    age = np.maximum((z["tick"] - plant_tick[r]) / 64, 0)
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        item = f["fields"]
    x = z["x"][:, 1].astype(float)
    live = x[:, :, 5] > 0
    hp = x[:, :, 5] / 100
    sign = np.where(z["i"] < 5, 1.0, -1.0)
    hero = row, z["i"]
    nlive = live.reshape(n, 2, 5).sum(2)
    left = nlive[row, z["i"] // 5]
    right = nlive[row, 1 - z["i"] // 5]
    z.update(plant=post, sign=sign, left=left, right=right)
    print(
        "open pre,post, post without T, no roster, tick mismatches",
        *(
            np.sum(z["open"] & flag)
            for flag in [~post, post, post & (nlive[:, 0] == 0), ~live.any(1), post != (x[:, :, 13].max(1) > 0)]
        ),
        flush=True,
    )
    # Permit all clocks, including after T elimination in postplant.
    x[:, :, 13] = post[:, None]
    arena = pd.get_dummies(d["map"]).to_numpy(float)

    def roster(p, secs, arenas):
        basic, m = common(p, secs, np.zeros((len(p), 2, 10)), np.zeros((len(p), 10), bool), arenas)
        return basic[:, :m]

    z["regular"] = roster(h[:, -1], d.seconds.to_numpy(), arena)
    z["exact"] = roster(x, z["seconds"], arena[r])

    def sides(v):
        return (v * live).reshape(n, 2, 5).sum(2)

    kit = item[:, :, 3] & live
    fire = z["pulse"][:, 0]
    gun = z["weapon"][:, 1]
    ready = (gun != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    primary = np.isin(gun, ["ak47", "m4a1", "m4a1_silencer", "awp", "aug", "famas", "galilar", "sg556"])
    own = np.arange(10) // 5 == z["i"][:, None] // 5
    stock = np.c_[
        left,
        right,
        left == 1,
        right == 1,
        left == 0,
        right == 0,
        sign,
        post,
        age,
        age * sign,
        (x[:, :, 12] * live).max(1),
        kit.sum(1),
        sides(hp),
        sides(x[:, :, 7] / 5000),
        sides(ready),
        sides(primary),
        sides(z["helmet"][:, 1]),
        hp[hero],
        ready[hero],
        primary[hero],
    ]
    # Use only planting position already observed and current live states.
    pos = np.where(post[:, None], marker[r], 0.0)
    dist = np.linalg.norm(x[:, :, :3] - pos[:, None], axis=-1)
    close = np.exp(-dist / 550)
    eta = dist / 225 + np.where(kit, 5.0, 10.0)
    slack = 40 - age - np.where(live[:, 5:], eta[:, 5:], 80).min(1)
    close_kit = (kit * close).sum(1)
    pressure = (
        np.c_[
            sides(close),
            sides(close * hp),
            close_kit,
            np.clip(slack, -12, 18),
            expit(-slack / 2),
            (age > 25),
            age * close_kit,
            age * nlive[:, 0],
            age * nlive[:, 1],
        ]
        * post[:, None]
    )
    route = routes(d, r, x[:, None])[:, 0].transpose(0, 2, 1)
    base, where = objective(live, route, z["seconds"], item)
    proximity = np.exp(-route / 700) * live[:, None]
    site = (proximity[:, :, :5] * hp[:, None, :5]).sum(2)
    guard = (proximity[:, :, 5:] * hp[:, None, 5:]).sum(2)
    contest = np.c_[
        site.min(1), guard.min(1), np.minimum(site, guard).sum(1), (site - guard).max(1), (site - guard).min(1)
    ]
    obj = np.c_[np.c_[base, where, contest] * (~post[:, None]), pressure] * sign[:, None]
    enemy = live[:, :, None] & live[:, None, :] & (own[:, :, None] != own[:, None, :])
    g = z["geom"][:, 1]
    threat = enemy * (0.15 * g[..., 3] + 0.65 * g[..., 6] + 0.2 * g[..., 7]) * (0.25 + 0.75 * ready[:, :, None])
    direct = threat[hero]
    incoming = threat[row, :, z["i"]]
    rivals = live & ~own
    # Include spacing, weapon pressure, and reported actions in the preceding half-second.
    support = threat * (own & (np.arange(10) != z["i"][:, None]))[:, :, None]
    danger = threat.max(1)
    aim = threat.max(2)

    def relative(v):
        return (v * live * own).sum(1) - (v * rivals).sum(1)

    spatial = np.c_[
        incoming.max(1),
        incoming.sum(1),
        direct.max(1),
        direct.sum(1),
        (incoming * (1 - support.max(1))).max(1),
        (incoming * direct).max(1),
        relative(danger),
        relative(danger * (1 - hp)),
        relative(aim),
        relative(threat.sum(1) - danger),
        relative(fire[:, :, 0]),
        relative(fire[:, :, 3]),
        relative(fire[:, :, 9]),
        (z["nav"][:, :, 0] * rivals).max(1),
        (z["nav"][:, :, 0] * rivals).sum(1),
    ]
    z["locked"] = ~post & ~(live & item[:, :, 0] & item[:, :, 1]).any(1)
    margin = nlive[:, 0] - nlive[:, 1]
    c4 = live & item[:, :, 0]
    defusing = live & (x[:, :, 12] > 0)
    urgency = np.exp((z["seconds"].clip(max=115) - 115) / 12) * (~post)
    role = (
        sign[:, None]
        * np.c_[
            base * (~post[:, None]),
            post,
            age,
            age > 30,
            age > 35,
            kit.any(1) & post,
            urgency,
            defusing.any(1),
            nlive[:, 0] == 0,
            post * margin,
            margin * urgency,
            (age >= 30) * ~kit.any(1),
        ]
    )
    phase = np.c_[stock, spatial, role]
    peer = np.where(live, rotate(live), np.arange(10))

    def access(hand, tools):
        np.testing.assert_array_equal(hand.sum(1), c4.sum(1))
        np.testing.assert_array_equal(tools.sum(1), kit.sum(1))
        gate = item.copy()
        gate[:, :, 0] = hand
        gate[:, :, 3] = tools
        _, where = objective(live, route, z["seconds"], gate)
        ct_eta = dist / 225 + np.where(tools, 5.0, 10.0)
        worth = np.where(live[:, 5:], ct_eta[:, 5:], 80).min(1)
        left_sec = 40 - age - worth
        stop = (age > 35) & ~defusing.any(1)
        g = close * tools
        potential = np.exp(-dist / 225) * live
        pressure = np.c_[
            sides(close),
            sides(close * hp),
            sides(potential),
            g.sum(1),
            np.clip(left_sec, -12, 18),
            expit(-left_sec / 2),
            age * g.sum(1),
            age * margin,
            left_sec < 0,
            stop,
            defusing.any(1) & (tools & defusing).any(1),
            potential[:, 5:].max(1),
            potential[:, :5].max(1),
            potential[:, 5:].max(1) * age,
        ]
        return np.c_[
            phase, sign[:, None] * np.c_[where * (~post[:, None]), contest * (~post[:, None]), pressure * post[:, None]]
        ]

    return dict(
        stock=stock,
        play=np.c_[stock, spatial],
        direct=np.c_[stock, spatial, obj],
        phase=phase,
        access=access(c4, kit),
        swap=access(c4[row[:, None], peer], kit[row[:, None], peer]),
    )


def terms(left, right, trade, repeat, size, other):
    a, b = left.astype(float), right.astype(float)
    return np.stack(
        [
            4 * (b - a),
            2 * (a + b),
            3 * a * b,
            4 * (b * (other == 1) - a * (size == 1)),
            4 * (b / other.clip(1) - a / size.clip(1)),
            3 * trade,
            3 * repeat,
        ],
        axis=-1,
    )


def probabilities(u, v, x, z, labels):
    left, right, trade, repeat = labels
    event = trade | repeat

    def binary(mask, y, extra=None, cases=None):
        a = x[mask] if extra is None else np.c_[x[mask], extra[mask]]
        beta = fit(a, y[mask].astype(float), 150)
        score = x[v] @ beta[: x.shape[1]]
        if extra is None:
            return expit(score)
        return expit(score[:, None] + cases @ beta[x.shape[1] :])

    # Conditional event type, then losses consistent with trade or repeat.
    has = binary(u, event) * z["active"][v]
    tr = binary(u & event, trade)
    mass = np.stack([1 - has, has * tr, has * (1 - tr)], axis=1)
    leftp = binary(u & ~trade, left, repeat[:, None] * 4, np.array([[0.0], [0.0], [4.0]]))
    leftp[:, 1] = 1
    leftp[z["left"][v] == 0] = 0
    rightp = binary(u & ~repeat, right, np.c_[left, trade] * 4, np.array([[0, 0], [4, 0], [4, 4]]))
    rightp[z["right"][v] == 0] = 0
    states = np.array(
        [
            (a, b, c == 1, c == 2)
            for c in range(3)
            for a in range(2)
            for b in range(2)
            if (c != 1 or a) and (c != 2 or b)
        ]
    )
    values = []
    for a, b, is_trade, is_repeat in states:
        c = is_trade + 2 * is_repeat
        m = leftp[:, c]
        q = 1 if is_repeat else rightp[:, a + is_trade]
        values.append(mass[:, c] * (m if a else 1 - m) * (q if b else 1 - q))
    law = np.stack(values, axis=1)
    np.testing.assert_allclose(law.sum(1), 1)
    return states, law


def panel(z, s, d, raw, target):
    r = z["r"]
    y = d.win.to_numpy(float)
    won = np.where(z["sign"] > 0, y[r], 1 - y[r])
    n = len(r)
    pred = {k: np.full(n, np.nan) for k in (*raw, "resource", "count", "path", "pred", "rule", "mix")}
    with np.load(CACHE) as f:
        ids = f["codes"]
        overlap = f["overlap"]
    train, test = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    if s == "strict":
        np.testing.assert_array_equal(train[:, r], z["train"]["strict"])
    hits = np.zeros(n)
    observed = terms(*target, z["left"], z["right"])
    law = np.full((n, 8), np.nan)
    for tr, te in zip(train, test, strict=True):
        if s == "clean":
            tr = tr & (overlap[np.unique(ids[te])].max(0)[ids] == 0)
        u, v = tr[r] & z["open"], te[r] & z["open"]
        if not v.any():
            continue
        hits[v] += 1
        # Independent training-fold prior on ordinary development snapshots.
        mu = z["regular"][tr].mean(0)
        sd = z["regular"][tr].std(0).clip(0.05)
        regular = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
        beta = fit(regular, y[tr], 100)
        prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ beta) * z["sign"]
        pred["resource"][v] = expit(prior[v])
        for key in ("stock", "play", "phase", "access", "direct"):
            x = intercept(design(raw[key], u))
            beta = fit(x[u], won[u], 300, prior[u])
            pred[key][v] = expit(prior[v] + x[v] @ beta)
            if key == "access":
                mean = raw[key][u].mean(0)
                sd = raw[key][u].std(0).clip(0.05)
                flip = intercept(((raw["swap"][v] - mean) / sd).clip(-5, 5))
                pred["swap"][v] = expit(prior[v] + flip @ beta)
        states, w = probabilities(u, v, x, z, target)
        law[v] = w
        grid = np.stack(
            [terms(*(np.full(v.sum(), k) for k in state), z["left"][v], z["right"][v]) for state in states], axis=1
        )
        for k, key in [(5, "count"), (7, "path")]:
            beta = fit(np.c_[x[u], observed[u, :k]], won[u], 300, prior[u])
            value = expit((prior[v] + x[v] @ beta[:-k])[:, None] + grid[:, :, :k] @ beta[-k:])
            pred[key][v] = (value * w).sum(1)
        # If a side has only one survivor, observing any team casualty
        # means elimination. Postplant losing all Ts is not terminal.
        a = (z["left"][v, None] == 1) & (states[:, 0] == 1)
        b = (z["right"][v, None] == 1) & (states[:, 1] == 1)
        ct_down = np.where(z["sign"][v, None] > 0, b, a)
        fixed = (a != b) & (ct_down | z["locked"][v, None])
        pred["rule"][v] = (np.where(fixed, b, value) * w).sum(1)
        pred["mix"][v] = 0.5 * (pred["direct"][v] + pred["path"][v])
        pred["pred"][v] = 0.5 * (pred["direct"][v] + pred["rule"][v])
    np.testing.assert_array_equal(hits, z["open"])
    for key, p in pred.items():
        pred[key] = np.where(z["sign"] > 0, p, 1 - p)
        assert np.isfinite(p[z["open"]]).all()
    return pred, law, states


def main():
    z = read()
    if not ITEM.exists():
        items(z)
    ground(z)
    d, h = development()[:2]
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    target = labels(z)
    ix = np.where(z["open"])[0]
    head = ix[first(z["r"][ix], z["tick"][ix], -ix)]
    scopes = dict(
        open=ix, active=np.where(z["active"])[0], first=head, pre=ix[~z["plant"][ix]], post=ix[z["plant"][ix]]
    )
    rows = []
    for s in ("strict", "clean", "teams", "maps"):
        pred, law, states = panel(z, s, d, raw, target)
        np.savez(
            OUT / f"dahliavalue-{s}-local.npz",
            kills=z["kills"],
            ongoing=z["open"],
            active=z["active"],
            plant=z["plant"],
            law=law,
            states=states,
            **pred,
        )
        for scope, k in scopes.items():
            tests = [
                ("direct", "pred"),
                ("stock", "pred"),
                ("resource", "stock"),
                ("play", "direct"),
                ("direct", "path"),
                ("count", "path"),
                ("path", "rule"),
                ("direct", "mix"),
                ("phase", "access"),
                ("swap", "access"),
                ("direct", "access"),
            ]
            evaluate(
                rows,
                s,
                "kill",
                scope,
                z["frame"].iloc[k].reset_index(drop=True),
                z["frame"].win.to_numpy(float)[k],
                {name: p[k] for name, p in pred.items()},
                tests,
                np.ones(len(k)),
            )
            for row in rows[-len(tests) :]:
                if scope == "open" or row["model"] == "pred":
                    print(
                        s,
                        scope,
                        len(k),
                        row["ref"],
                        row["model"],
                        *(round(row[key], 7) for key in ("base", "score", "gain", "low", "high", "base_ece", "ece")),
                        flush=True,
                    )
    pd.DataFrame(rows).to_csv(OUT / "dahliavalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
