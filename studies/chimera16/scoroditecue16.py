"""Scorodite. Which teammate will hit the shooter next, and in time?

Development spectator clocks at a Rhodonite nonlethal wound (primary) and
a separate update after 16 ticks with both still alive, no opposing gun
damage yet to the shooter since impact, live round and preplant. Predict
the first unique opposing gun HP to the shooter in ticks 1..128 after
the wound. Four teammates times strictly before or after the wounded
player's death by any cause, plus null. Null includes a reply by the
wounded player first, ties in hitter or death timing, and no reply.
Stop at round end. A reply before death need not keep anyone alive.
Episodes can overlap. Tests do not establish knowledge, intent or cause.

Fit event risk, then conditional teammate choice, then probability of
reply before death for every such choice. Multiply held probabilities.
Primary strict nine-class Brier, full vs base (duel activity, helper
spacing, weapon state, lines with a smoke proxy). Full adds helper
aim, recent gun and step reports and motion. Old uses activity 16 ticks
earlier with present geometry. Wrong rotates activity among live helpers.
Still drops motion. Quiet drops reports. Matched keeps full event risk
but uses base helper assignment and timing. Direct fits two independent
event probabilities for before and after and separate teammate ranks,
renormalizing when their sum exceeds one. Controls are exploratory.

For round prediction fit prices with the three realized outcomes on
training cases only. Mix at predicted odds and compare to fitting the
same direct current features. Exploratory route separates an unambiguous
first reply by the victim within the null class. Oracles insert the true
outcomes for diagnosis only. First alerts per round choose a single teammate. Lead is
time to their damage in correct calls. Clean adds a full second of lead
and no helper gunshot in ticks -32..63 relative to that alert. Save
requires the named helper to kill the shooter by gun and the victim to
remain alive through tick +128. Trade requires the shooter to kill
the victim by gun before the helper hits, and the helper to kill the
shooter by gun within 96 ticks of the victim's death and by +128. Both
require the helper to survive the return kill tick. Shots and steps are the helper's
recorded actions, not evidence the helper heard the fight. Static wall
and smoke probes and positive flash reports are visibility proxies.
Refit on strict (both teams, event and map excluded), teams and event
excluded, and map excluded. Resample series at fixed predictions.
"""

import numpy as np
import pandas as pd
from cobaltitecue16 import rank_beta, scaled
from competition16 import degrees
from gapfresh16 import rotate
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from petalitecue16 import first
from rhodonitecue16 import groups, load, probes, state
from scipy.special import expit, softmax
from tidetail16 import intervals


def actions(z, age):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    step = e[:, 5] == 3
    gun = (e[:, 5] == 2) & (e[:, 4] == 1)

    def recent(take):
        r, t, k = e[take & (e[:, 2] >= 0), :3].T
        assert t.max() < 1_000_000
        ts = np.sort((10 * r + k) * 1_000_000 + t)
        clock = (10 * z["r"][:, None] + np.arange(10)) * 1_000_000 + z["tick"][:, None] + age
        j = np.searchsorted(ts, clock, side="right")
        gap = clock - ts[(j - 1).clip(0)]
        return np.where((j == 0) | (gap > 32), 0, np.exp(-gap / 12))

    return recent(gun), recent(step)


def sample(d, raw, age):
    i = raw["i"]
    hit = raw["hit"][np.arange(len(i)), :, i]
    dt = hit.min(1)
    ok = np.ones(len(i), bool)
    if age:
        ok = (dt > age) & (raw["pair"] > age).all(1) & (raw["remaining"] > age) & (raw["plant"] > raw["tick"] + age)
    z = {k: v[ok] for k, v in raw.items()}
    r = np.arange(ok.sum())
    dt = dt[ok]
    hit = hit[ok]
    j = z["j"]
    z["frame"] = d.iloc[z["r"]].reset_index(drop=True)
    z["frame"]["seconds"] = (z["tick"] + age - z["start"]) / 64
    z["cur"] = z["x"][:, 2 + age // 8]
    if not age:
        with np.load(OUT / "refugegrid-local.npz") as f:
            data = f["x"]
            np.testing.assert_array_equal(f["off"][[1, 2, 5]], [-32, -16, 0])
            ix = np.arange(len(data))
            mask = (data[ix, 5, f["i"], 5] > 0) & (data[ix, 5, f["j"], 5] > 0)
            np.testing.assert_array_equal(data[mask, 2], z["x"][:, 0])
            z["past"] = (data[mask, 2, :, :2] - data[mask, 1, :, :2]) / 2
    live = z["cur"][:, :, 5] > 0
    np.testing.assert_array_equal(live, (z["now"][:, :, 5] > 0) & (z["lag"] > age))
    helpers = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    valid = live[r[:, None], helpers]
    t = z["pair"][:, 0]
    unique = (dt <= 128) & ((hit == dt[:, None]).sum(1) == 1)
    h = hit.argmin(1)
    event = unique & (h != j) & (t != dt)
    actual = ((helpers == h[:, None]) & event[:, None])[:, :, None] * np.c_[dt < t, dt > t][:, None, :]
    assert (actual.sum((1, 2)) == event).all() and not actual[~valid].any()
    z.update(
        self_reply=unique & (h == j), actual=actual, dt=dt, h=h, helpers=helpers, valid=valid, event=event, age=age
    )
    return z


def endings(z):
    # Retrospective summaries for correct alerts only.
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    log = e[(e[:, 2] >= 0) & (e[:, 4] == 1)]
    r, t, k, j, _, kind, _ = log.T
    gun = (kind == 1) & (j >= 0) & (j // 5 != k // 5)
    death = np.sort((r[gun] * 10 + j[gun]) * 1_000_000 + t[gun])
    v, s = z["pair"].T
    h = z["h"]
    a = z["i"]
    w = z["j"]
    u = np.arange(len(a))

    def killed(index, delay, by):
        q = (10 * z["r"] + index) * 1_000_000 + z["tick"] + delay
        return (delay <= 128) & (z["killer"][u, index] == by) & np.isin(q, death)

    kill = z["event"] & killed(a, s, h) & (z["lag"][u, h] > s)
    z["save"] = kill & (v > 128)
    z["trade"] = kill & killed(w, v, a) & (v < z["dt"]) & (s - v <= 96)
    shot = np.sort((r[kind == 2] * 10 + k[kind == 2]) * 1_000_000 + t[kind == 2])
    now = (10 * z["r"] + h) * 1_000_000 + z["tick"] + z["age"]
    quiet = np.searchsorted(shot, now - 32) == np.searchsorted(shot, now + 64)
    z["clean"] = z["event"] & quiet & (z["dt"] - z["age"] >= 64)
    assert not (z["save"] & z["trade"]).any()


def inputs(z):
    age = z["age"]
    x = z["cur"]
    r = np.arange(len(x))
    a = z["i"]
    v = z["j"]
    k = z["helpers"]
    valid = z["valid"]
    idx = (r[:, None], k)
    prev = z["x"][:, 1 + age // 8]
    sight, _ = probes(z, z["frame"], x, prev)
    live = x[:, :, 5] > 0
    aim = degrees(x)
    p = state(z, age, x)
    local = [z["j"] < 5, z["frame"].seconds.to_numpy() / 115, z["dmg"] / 100]
    for start, stop in [(a, v), (v, a)]:
        theta = aim[r, start, stop]
        local.extend([np.exp(-theta / 6), np.exp(-theta / 25), sight[r, start, stop], x[r, start, 14] > 0])
    core = np.column_stack([p, *local])
    line = sight[r, :, a]
    clear = line & (x[:, :, 14] == 0)

    def distance(target):
        return np.linalg.norm(x[:, :, :3] - x[r, target, None, :3], axis=-1)

    d = distance(a)
    near = distance(v)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    basics = [
        np.exp(-near / 550),
        np.exp(-d / 850),
        np.log1p(d) / 8,
        line,
        clear,
        x[:, :, 14] > 0,
        ready,
        x[:, :, 7] / 4500,
        x[:, :, 10],
        x[:, :, 5] / 100,
    ]
    peer = rotate(live & z["own"] & (np.arange(10) != v[:, None]))

    def blocks(old, wrong):
        q = 2 + age // 8 - 2 * old
        # Historical orientation and actions at the stale read.
        yaw = x.copy()
        yaw[:, :, 3:5] = z["x"][:, q, :, 3:5]
        theta = degrees(yaw)[r, :, a]
        gun, step = actions(z, age - 16 * old)
        move = (z["x"][:, q, :, :2] - z["x"][:, q - 2, :, :2]) / 2 if q >= 2 else z["past"]
        if wrong:
            theta, gun, step, move = [k[r[:, None], peer] for k in (theta, gun, step, move)]
        face = np.exp(-theta / 9)
        lock = face * clear
        values = [face, np.exp(-theta / 35), lock, lock * ready, np.exp(-theta / 3) * clear]
        noise = [gun, step, gun * lock]
        delta = x[r, a, None, :2] - x[:, :, :2]
        speed = np.linalg.norm(move, axis=2) / 32
        toward = (move * delta).sum(2) / np.linalg.norm(delta, axis=2).clip(1) / 32
        motion = [speed.clip(0, 1.5), toward.clip(-1.5, 1.5), lock * (speed < 0.25)]
        return values, noise, motion

    look, sound, motion = blocks(False, False)
    features = {
        "base": [],
        "full": look + sound + motion,
        "still": look + sound,
        "quiet": look + motion,
        "old": [x for part in blocks(True, False) for x in part],
        "wrong": [x for part in blocks(False, True) for x in part],
    }
    data = {}
    for name, extra in features.items():
        h = np.stack([v[idx] for v in basics + extra], -1).astype(float)
        maxima = np.where(valid[:, :, None], h, -np.inf).max(1)
        maxima[~valid.any(1)] = 0
        agg = np.c_[core, maxima[:, [0, 1, 3, 4, 6, 7]], maxima[:, len(basics) :]]
        data[name] = (h, agg)
        assert np.isfinite(h).all() and np.isfinite(agg).all()
    z["theta"] = aim[r, :, a][idx]
    z["line"] = clear[idx]
    return core, data


def rank(x, z, use, test):
    mask = z["valid"]
    j = z["actual"].any(2).argmax(1)
    beta = rank_beta(x[use], mask[use], j[use])
    return softmax(np.where(mask[test], x[test] @ beta, -np.inf), axis=1)


def fit(z, core, data, cv, strict):
    actual = z["actual"]
    valid = z["valid"]
    event = z["event"]
    before, after = actual.any(1).T
    n = len(event)
    models = list(data) if strict else ["base", "full"]
    odds = {name: np.zeros_like(actual, dtype=float) for name in models + ["direct", "matched", "uniform"]}
    rates = {name: np.zeros(n) for name in models}
    side = np.c_[before, after, ~event]
    self_reply = z["self_reply"]
    assert not (event & self_reply).any()
    expanded = np.c_[before, after, self_reply, ~event & ~self_reply]
    prices = np.zeros((n, 3))
    route = np.zeros((n, 4))
    reply = np.zeros(n)
    direct = np.zeros(n)
    win = z["win"]
    chosen = actual.any(2).argmax(1)
    row = np.arange(n)
    for train, test in zip(*cv, strict=True):
        assert not (train & test).any()
        use = train & event
        eligible = train & valid.any(1)
        ask = test & valid.any(1)
        assert ask.any()
        for name in models:
            h, agg = data[name]
            x = scaled(agg, eligible)
            rates[name][ask] = expit(x[ask] @ logistic(x[eligible], event[eligible], penalty=120))
            # Which helper and when, conditional on an observed training response.
            who = rank(h, z, use, ask)
            selected = h[row, chosen]
            inp = np.c_[core, selected][use]
            mu = inp.mean(0)
            sd = inp.std(0).clip(0.025)
            coef = logistic(np.c_[np.ones(len(inp)), ((inp - mu) / sd).clip(-5, 5)], before[use], penalty=75)
            g = np.concatenate([np.broadcast_to(core[ask, None, :], (*h[ask].shape[:2], core.shape[1])), h[ask]], -1)
            p = expit(coef[0] + ((g - mu) / sd).clip(-5, 5) @ coef[1:])
            odds[name][ask] = rates[name][ask, None, None] * who[:, :, None] * np.stack([p, 1 - p], -1)
            if name == "full":
                for j, target in enumerate([before, after]):
                    prob = expit(x[ask] @ logistic(x[eligible], target[eligible], penalty=120))
                    odds["direct"][ask, :, j] = prob[:, None] * rank(h, z, train & target, ask)
                raw = scaled(agg, train)
                direct[test] = expit(raw[test] @ logistic(raw[train], win[train], penalty=100))
                beta = logistic(np.c_[raw[train], 3 * side[train]], win[train], penalty=100)
                prices[test] = expit((raw[test] @ beta[:-3])[:, None] + 3 * beta[-3:])
                beta = logistic(np.c_[raw[train], 3 * expanded[train]], win[train], penalty=100)
                route[test] = expit((raw[test] @ beta[:-4])[:, None] + 3 * beta[-4:])
                null = train & ~event
                reply[test] = expit(raw[test] @ logistic(raw[null], self_reply[null], penalty=100))
                q = before[use].mean()
                odds["uniform"][ask] = rates["full"][ask, None, None] * who[:, :, None] * np.array([q, 1 - q])
    odds["direct"] /= odds["direct"].sum((1, 2), keepdims=True).clip(1)
    odds["matched"] = odds["base"] * (rates["full"] / rates["base"].clip(1e-15))[:, None, None]
    np.testing.assert_allclose(odds["matched"].sum((1, 2)), rates["full"])
    money = dict(raw=direct, oracle=(prices * side).sum(1))
    for name, y in odds.items():
        assert (y >= 0).all() and not y[~valid].any()
        mass = y.sum((1, 2))
        assert mass.max() <= 1 + 1e-7
        money[name] = (np.c_[y.sum(1), 1 - mass] * prices).sum(1)
    money["oracle_route"] = (route * expanded).sum(1)
    missing = 1 - rates["full"]
    branches = np.c_[odds["full"].sum(1), missing * reply, missing * (1 - reply)]
    np.testing.assert_allclose(branches.sum(1), 1.0)
    money["route"] = (route * branches).sum(1)
    return odds, money


def calls(rows, z, odds):
    label = z["actual"]
    n = len(label)
    nround = len(np.unique(z["r"]))
    age = z["age"]
    u = np.arange(n)
    for k, cut in [("before", 0.20), ("after", 0.20), ("either", 0.35)]:

        def at(p, k=k):
            return p.sum(2) if k == "either" else p[:, :, int(k == "after")]

        true = at(label).astype(bool)
        for name in ["base", "direct", "full"]:
            estimate = at(odds[name])
            j = estimate.argmax(1)
            risk = estimate[u, j]
            call = first(z, risk, cut)
            hit = true[u, j]
            correct = call[hit[call]]
            lead = z["dt"][correct] - age
            rows.append(
                dict(
                    split="strict",
                    age=age,
                    target="call_" + k,
                    n=len(call),
                    rounds=nround,
                    model=name,
                    threshold=cut,
                    coverage=len(call) / nround,
                    expected=risk[call].sum(),
                    events=len(correct),
                    miss=len(call) - len(correct),
                    half=(lead >= 32).sum(),
                    second=(lead >= 64).sum(),
                    lead=np.median(lead) / 64 if len(lead) else np.nan,
                    clean=z["clean"][correct].sum(),
                    save=z["save"][correct].sum(),
                    trade=z["trade"][correct].sum(),
                    same_name=(z["event"][call] & (z["helpers"][call, j[call]] == z["h"][call])).sum(),
                    survive=(z["pair"][correct, 0] > 128).sum(),
                    won=z["win"][correct].sum(),
                    positive=true.any(1).sum(),
                )
            )
            if name != "full" or k == "either":
                continue
            for success in [True, False]:
                use = call[hit[call] == success]
                if not len(use):
                    continue
                base = at(odds["base"])[u, j]
                delta = risk - base + 0.2 * success * (z["dt"] - age >= 32)
                for ix in use[np.argsort(-delta[use])[:2]]:
                    f = z["frame"].iloc[ix]
                    print(
                        "example",
                        age,
                        k,
                        success,
                        f.pair,
                        f["map"],
                        f["round"],
                        z["tick"][ix],
                        slot(z["i"][ix]),
                        slot(z["j"][ix]),
                        slot(z["helpers"][ix, j[ix]]),
                        round(risk[ix], 3),
                        round(base[ix], 3),
                        round(z["theta"][ix, j[ix]], 2),
                        z["line"][ix, j[ix]],
                        "first",
                        slot(z["h"][ix]) if z["dt"][ix] <= 128 else "none",
                        z["dt"][ix],
                        "death",
                        z["pair"][ix],
                        "won",
                        int(z["win"][ix]),
                        flush=True,
                    )


def scores(rows, z, split, odds, money):
    target = z["actual"].astype(float)
    losses = {}
    for model, p in odds.items():
        e = p - target
        none = e.sum((1, 2)) ** 2
        vals = dict(
            joint=(e**2).sum((1, 2)) + none,
            helper=(e.sum(2) ** 2).sum(1) + none,
            timing=(e.sum(1) ** 2).sum(1) + none,
            before=(e[:, :, 0] ** 2).sum(1) + e[:, :, 0].sum(1) ** 2,
            after=(e[:, :, 1] ** 2).sum(1) + e[:, :, 1].sum(1) ** 2,
            any=none,
        )
        for k, v in vals.items():
            losses.setdefault(k, {})[model] = v
    losses["win"] = {k: (v - z["win"]) ** 2 for k, v in money.items()}
    for k, bank in losses.items():
        names = ["base", "direct", "matched", "uniform"]
        if split == "strict":
            names += ["still", "quiet", "old", "wrong"]
        if k == "win":
            names += ["raw"]
        if k == "any":
            names = [t for t in names if t not in ("matched", "uniform")]
        if k == "helper":
            names.remove("uniform")
        pairs = [(q, "full") for q in names]
        if k == "win":
            pairs.extend([("full", "oracle"), ("full", "route"), ("raw", "route"), ("route", "oracle_route")])
        for scope in ["all", "first"] if k in ["joint", "win"] else ["all"]:
            take = first(z, np.ones(len(target)), 0) if scope == "first" else np.arange(len(target))
            diff = np.column_stack([(bank[a] - bank[b])[take] for a, b in pairs])
            ci = intervals(z["frame"].iloc[take], np.full(len(take), 1 / len(take)), diff)
            for j, (a, b) in enumerate(pairs):
                row = dict(
                    split=split,
                    age=z["age"],
                    target=k,
                    scope=scope,
                    n=len(take),
                    reference=a,
                    model=b,
                    base=bank[a][take].mean(),
                    brier=bank[b][take].mean(),
                    gain=diff[:, j].mean(),
                    **{t: v[j] for t, v in ci.items()},
                )
                rows.append(row)
                if scope == "all" and (
                    (k == "joint" and a in ("base", "direct", "wrong", "old")) or (k == "win" and a == "raw")
                ):
                    print(
                        split,
                        z["age"],
                        k,
                        a,
                        *[round(row[t], 6) for t in ["base", "brier", "series_low", "series_high"]],
                        flush=True,
                    )


def main():
    d, z = load()
    rows = []
    for age in [0, 16]:
        t = sample(d, z, age)
        endings(t)
        core, data = inputs(t)
        print("eligible", age, len(core), t["actual"].sum((0, 1)), flush=True)
        before, after = t["actual"].any(1).T
        for what, use in [
            ("before", before),
            ("after", after),
            ("self", t["self_reply"]),
            ("other", ~t["self_reply"] & ~t["event"]),
        ]:
            death = t["pair"][use] <= 128
            rows.append(
                dict(
                    split="observed",
                    age=age,
                    target=what,
                    n=use.sum(),
                    survive=(~death[:, 0]).sum(),
                    clean=t["clean"][use].sum(),
                    save=t["save"][use].sum(),
                    trade=t["trade"][use].sum(),
                    shooter_dead=death[:, 1].sum(),
                    both_dead=death.all(1).sum(),
                    won=t["win"][use].sum(),
                )
            )
        for name, cv in groups(d, t):
            odds, money = fit(t, core, data, cv, name == "strict")
            scores(rows, t, name, odds, money)
            if name == "strict":
                calls(rows, t, odds)
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "scoroditecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
