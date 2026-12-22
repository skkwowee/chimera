"""Serandite. What happens after the first exchange?

Development spectator forecasts. Use one record per Pectolite duel clock,
earliest separately by round. Estimate the first event within 64 ticks:
unresolved, victim death, living-victim allied damage or attacker death
without earlier help. Terminal outcomes at +128 are neither death, victim
only, attacker only, both without a strict trade, both with allied trade
or both with an opposing trade. Strict requires one duelist gun-killing
the other and a living-at-query teammate of the slain player gun-killing
the killer strictly later, within 96 ticks and by +128. Round end stops
observation. Surviving the window does not imply surviving the round.

Estimate a law conditional on each possible first event on training data.
For a death-first branch, separately model each eligible teammate's chance
of a return kill. Sum across players and preserve the fitted proportions
of the other terminal outcomes. Pool both sides, flipping duelist roles
for the attacker-first branch. All forecasts use only the initial reading,
integrating over every possible branch. The realized event enters only
training labels and descriptive analyses, never held forecast inputs.
Named scores for returns after a death-first branch are unconditional
probabilities of both events. Ranking is conditional on a strict return
actually occurring and multiple available responders. Blind ranks across both
sides without the eventual return side, other ranks condition on that side.

Win prices average over terminal outcomes, optionally incorporating the
first event. Series intervals are paired, fixed-score, exploratory. Held
opponent locations and timers are replay evidence only. Repeated fits
reuse a single opportunity build and raw weapon scan.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pectolitevalue16 as p
from pectolitevalue16 import ar, bu, c, j, jo, w

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-seranditevalue.csv"
REPORT = c.OUT / "seranditevalue.csv"
FAMILY = ("ready", "motion", "wrong", "current")
MAIN = "named"
V = np.array([0, 1, 0, 1, 1, 1])
A = np.array([0, 0, 1, 1, 1, 1])


def terminal(z, cues, y, code):
    n = len(code)
    with np.load(c.OUT / "popfire-local.npz") as f:
        ix, events = c.window(f["events"], z["r"], z["tick"], 128)
    _, tick, src, dst, gun, kind, _ = events.T
    lag = tick - z["tick"][ix]
    good = (kind == 1) & (gun == 1) & (src >= 0) & (lag > 0) & (lag <= 128)

    def trade(shooter, victim, helper):
        kill = good & (src == shooter[ix]) & (dst == victim[ix])
        t = np.full(n, 999)
        np.minimum.at(t, ix[kill], lag[kill])
        ok = good & (dst == shooter[ix]) & helper[ix, src] & (lag > t[ix]) & (lag <= t[ix] + 96)
        u = np.full((n, 10), 999)
        np.minimum.at(u, (ix[ok], src[ok]), lag[ok])
        return t, u

    v, h = trade(z["j"], z["v"], cues["helper"])
    a, g = trade(z["v"], z["j"], cues["rival"])
    allied = h.min(1) <= 128
    enemy = g.min(1) <= 128
    np.testing.assert_array_equal(allied, y["trade"])
    label = y["victim128"].astype(int) + 2 * y["attacker128"]
    assert (label[allied | enemy] == 3).all() and not (allied & enemy).any()
    label[allied] = 4
    label[enemy] = 5
    role = np.where(cues["helper"], 1, 3)
    alive = cues["live"]
    actual = (code[:, None] == role) & alive & (np.minimum(h, g) <= 128)
    assert np.all(np.isin(label[code == 1], [1, 3, 4]))
    assert np.all(np.isin(label[code == 3], [2, 3, 5]))
    np.testing.assert_array_equal(actual.sum(1), ((code == 1) & allied) | ((code == 3) & enemy))
    clock = np.where(cues["helper"], h, g)
    when = np.minimum(v, a)
    print("branches", pd.crosstab(code, label).to_numpy().tolist())
    return label, actual, role, clock, when


def prepare(z, cues, options, stats, items, pressure):
    r, b = np.nonzero(cues["live"])
    friend = cues["helper"][r, b]
    v = np.where(friend, z["v"][r], z["j"][r])
    a = np.where(friend, z["j"][r], z["v"][r])
    equip = bu.loadout(z, stats, items)
    base = bu.geometry(z, pressure)
    pair = base[:, :12].reshape(len(base), 2, 6)
    hp = z["pos"][:, :, 5] / 100
    i = (~friend).astype(int)
    same = np.arange(10) // 5 == b[:, None] // 5
    count = (same & cues["live"][r]).sum(1)
    side = np.c_[
        friend, hp[r, v], hp[r, a], pair[r, i], pair[r, 1 - i], equip[r, v], equip[r, a], equip[r, b, :4], count / 4
    ]
    features = {k: np.c_[options[k][r, b], side] for k in FAMILY}
    return r, b, features


def named_forecast(local, role, actual, code, cv):
    r, b, features = local
    source = code[r] == role[r, b]
    aligned = cv[0][:, r] & source[None, :], cv[1][:, r]
    slots = np.arange(len(r))
    eligible = np.ones(len(r), bool)
    out = {}
    for k, x in features.items():
        law = p.logistic(x, aligned, slots, actual[r, b], eligible)
        full = np.zeros_like(actual, float)
        full[r, b] = law
        out[k] = full
    return out


def norm(q):
    return q / q.sum(-1, keepdims=True).clip(1e-10)


def transitions(pooled, y, code, label, cv):
    x, keys = pooled
    truth = np.eye(6)[label]
    raw = np.c_[truth, y["win"], y["up320"], y["down320"], (code == 2) & (label == 2)]
    r = np.arange(len(x))
    direct = ar.fit(x, keys, raw, cv, r)
    choices = (
        ("ready", "ready"),
        ("wrong", "wrong"),
        ("motion", "motion"),
        ("current", "current"),
        ("two", "two_ready"),
        ("pair", "base"),
    )
    inside = {k: [] for k, _ in choices}
    for state in range(4):
        fold = cv[0] & (code == state), cv[1]
        result = ar.fit(x, keys, raw, fold, r)
        for name, tag in choices:
            q = result[tag]
            legal = q[:, :6].copy()
            if state == 1:
                legal[:, [0, 2, 5]] = 0
            if state == 3:
                legal[:, [0, 1, 4]] = 0
            inside[name].append(norm(legal))
    return direct, {k: np.stack(v, axis=1) for k, v in inside.items()}


def replace(branch, individual, role):
    out = branch.copy()
    returns = np.zeros_like(individual)
    for state, index in [(1, 4), (3, 5)]:
        size = individual * (role == state)
        total = size.sum(1).clip(0, 1)
        returns += norm(size) * total[:, None]
        out[:, state, index] = 0
        out[:, state] = norm(out[:, state]) * (1 - total[:, None])
        out[:, state, index] = total
    np.testing.assert_allclose(out.sum(2), 1)
    return out, returns


def mixtures(mass, branch, slot, role):
    joints = {}
    named = {}

    def use(name, head, law):
        weights = mass[head][:, -1]
        q = weights[:, :, None] * law
        np.testing.assert_allclose(q.sum((1, 2)), 1)
        joints[name] = q

    for token in FAMILY:
        law, person = replace(branch[token], slot[token], role)
        head = "clock_log_" + token
        key = MAIN if token == "ready" else token
        use(key, head, law)
        weights = mass[head][:, -1]
        named[key] = np.where(role == 1, weights[:, 1:2], weights[:, 3:4]) * person
        np.testing.assert_allclose(named[key].sum(1), joints[key][:, 1, 4] + joints[key][:, 3, 5])
    best = replace(branch["ready"], slot["ready"], role)[0]
    use("pooled", p.PRIMARY, branch["ready"])
    use("independent_clock", "direct_log_ready", best)
    use("backward", "clock_reversed_time", best)
    use("pooled_clock", "clock_pool_ready", best)
    use("pair_clock", p.PRIMARY, branch["pair"])
    use("both_sides", p.PRIMARY, branch["two"])
    use("both_named", p.PRIMARY, replace(branch["two"], slot["ready"], role)[0])
    return joints, named


def prices(cv, y, code, label, stock, raw, joints):
    event = np.eye(4)[code]
    truth = np.eye(6)[label]
    terminal = {k: q.sum(1) for k, q in joints.items()}
    for k in ("base", "two_ready", "one_ready", "ready", "stock"):
        terminal["direct_" + k] = norm(raw[k][:, :6])
    matrix = np.c_[V, A, V * A, np.eye(6)[:, 4:]]
    out = jo.table(cv, stock, label, y["win"], matrix)
    joint_state = np.c_[np.repeat(np.eye(4)[:, 1:], 6, axis=0), np.tile(matrix, (4, 1))]
    price = jo.table(cv, stock, code * 6 + label, y["win"], joint_state)
    win = {k: (q * out).sum(1) for k, q in terminal.items()}
    for k in (MAIN, "pooled", "both_named"):
        win[k + "_joint"] = (joints[k].reshape(len(code), -1) * price).sum(1)
    win["baseline"] = jo.table(cv, stock, np.zeros(len(stock), int), y["win"], np.empty((1, 0)))[:, 0]
    win["flat"] = raw["ready"][:, 6]
    first = jo.table(cv, stock, code, y["win"], np.eye(4)[:, 1:])
    win["first"] = (joints[MAIN].sum(2) * first).sum(1)
    np.testing.assert_allclose(event.sum(1), 1)
    return terminal, truth, win


def stats(rows, z, frame, y, code, label):
    groups = dict(all=np.ones(len(frame), bool), first=np.zeros(len(frame), bool))
    groups["first"][np.unique(z["r"], return_index=True)[1]] = True
    for mode, m in groups.items():
        for e, mask in enumerate(np.eye(4, dtype=bool)[code].T):
            for k in range(7):
                keep = m & mask
                if k < 6:
                    keep &= label == k
                if not keep.any():
                    continue
                val = np.c_[y["win"], y["up320"], y["down320"]][keep]
                interval = (
                    c.intervals(frame.loc[keep], np.ones(keep.sum()), val) if frame.series[keep].nunique() > 1 else None
                )
                for col, task in enumerate(("won", "up320", "down320")):
                    rows.append(
                        dict(
                            split="observed",
                            scope=mode,
                            task=task,
                            n=keep.sum(),
                            model="event" + str(e),
                            ref="terminal" + str(k),
                            positive=val[:, col].sum(),
                            observed=val[:, col].mean(),
                            series_low=interval["series_low"][col] if interval is not None else None,
                            series_high=interval["series_high"][col] if interval is not None else None,
                        )
                    )


def evaluate_scores(rows, z, frame, s, y, terms, truth, win, actual, named, code, label, raw, joints):
    def test(tag, truth_, pred, main=(MAIN,)):
        c.assess(rows, z, frame, s, tag, truth_, pred, main)

    test("win", y["win"], win, [MAIN, "named_joint", "direct_two_ready"])
    test("terminal", truth, terms, [MAIN, "both_named", "pooled"])
    for key, vec in dict(
        trade=np.eye(6)[4],
        counter=np.eye(6)[5],
        survive=1 - V,
        attacker=A,
        advantage=np.eye(6)[2],
        disadvantage=np.eye(6)[1],
        mutual=V * A,
    ).items():
        test(key, truth @ vec, {tag: q @ vec for tag, q in terms.items()})
    test(
        "help_survive",
        (code == 2) & (label == 2),
        dict({tag: q[:, 2, 2] for tag, q in joints.items()}, direct=raw["ready"][:, 9]),
    )
    test("person", actual, named)
    test("response", actual.any(1), {k: q[:, 1, 4] + q[:, 3, 5] for k, q in joints.items()})


def examples(rows, z, frame, s, y, cues, label, code, actual, role, clock, when, named, joint, terms):
    both = actual.any(1)
    truth = actual.argmax(1)
    side = np.where(code[:, None] == 1, cues["helper"], cues["rival"])
    closest = np.where(side, cues["distance"], np.inf).argmin(1)
    primary = (named[MAIN] * side).argmax(1)
    target = clock.min(1)
    for mode, ok in (("blind", both), ("all", both), ("ally", both & (code == 1)), ("rival", both & (code == 3))):
        valid = cues["live"] if mode == "blind" else side
        eligible = ok & (valid.sum(1) >= 2)
        ix = np.flatnonzero(eligible)
        if not len(ix):
            continue
        ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
        pred = {k: (q * valid).argmax(1) for k, q in named.items()}
        pred["nearest"] = np.where(valid, cues["distance"], np.inf).argmin(1)
        match = np.column_stack([v[ix] == truth[ix] for v in pred.values()]).astype(float)
        gain = match[:, [list(pred).index(MAIN)]] - match
        band = c.intervals(frame.iloc[ix], np.ones(len(ix)), gain)
        for i, name in enumerate(pred):
            rows.append(
                dict(
                    split=s,
                    scope=mode,
                    task="rank",
                    model=MAIN,
                    ref=name,
                    n=len(ix),
                    score=match[:, list(pred).index(MAIN)].mean(),
                    base=match[:, i].mean(),
                    gain=gain[:, i].mean(),
                    lead=np.median(target[ix]) / 64,
                    delay=np.median(target[ix] - when[ix]) / 64,
                    series_low=band["series_low"][i],
                    series_high=band["series_high"][i],
                )
            )
    if s != "strict":
        return
    for task, truth_, q in (
        ("trade", label == 4, terms[MAIN][:, 4]),
        ("safe", (code == 2) & (label == 2), joint[MAIN][:, 2, 2]),
        ("response", both, named[MAIN].sum(1)),
    ):
        for cut in (0.15, 0.20, 0.25, 0.3, 0.4, 0.5):
            ix = np.flatnonzero(q >= cut)
            ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
            if len(ix) < 10:
                continue
            matched = truth_[ix]
            band = c.intervals(frame.iloc[ix], np.ones(len(ix)), matched[:, None])
            lead = cues["first"] if task == "safe" else target
            rows.append(
                dict(
                    split="alert",
                    scope="first",
                    task=task,
                    model=MAIN,
                    n=len(ix),
                    cut=cut,
                    positive=matched.sum(),
                    miss=(~matched).sum(),
                    forecast=q[ix].mean(),
                    observed=matched.mean(),
                    series_low=band["series_low"][0],
                    series_high=band["series_high"][0],
                    lead=np.median(lead[ix[matched]]) / 64 if matched.any() else None,
                )
            )
    for key, condition in dict(
        far=both & (truth == primary) & (closest != truth) & (code == 1),
        miss=~both & (code == 1),
        counter=both & (code == 3) & (truth == primary),
        wrong=both & (truth != primary),
    ).items():
        idx = np.flatnonzero(condition)
        if not len(idx):
            continue
        i = idx[named[MAIN].max(1)[idx].argmax()]
        f = frame.iloc[i]
        print(
            "case",
            key,
            f.pair,
            f["map"],
            f["round"],
            z["tick"][i],
            "v a",
            z["v"][i],
            z["j"][i],
            "nearest predicted actual",
            closest[i],
            primary[i],
            truth[i] if both[i] else None,
            "p",
            round(named[MAIN][i, primary[i]], 3),
            "times",
            when[i],
            target[i],
            "win",
            y["win"][i],
        )


def evaluate(world, data, dest):
    start = time.monotonic()
    frame, z, x, y, stats_, items = p.sample(*data)
    pressure, clock, _ = jo.outcomes(z, y)
    cues = w.labels(z, y)
    when, code, credit = p.events(y, cues, clock)
    label, actual, role, trades, killed = terminal(z, cues, y, code)
    bank = w.projections(frame, z, cues)
    options = w.context(z, cues, bank, stats_, items)
    stock, pooled, local, r, b = p.inputs(z, x, stats_, items, cues, options, pressure)
    helpers = prepare(z, cues, options, stats_, items, pressure)
    rows = []
    stats(rows, z, frame, y, code, label)
    print("samples", len(code), len(helpers[0]), round(time.monotonic() - start, 1))
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        est = p.hazards(pooled, local, r, b, when, code, credit, cv)
        mass, _ = p.integrate(est)
        prior, _, _ = p.forecast(cv, stock, y, code, mass, pooled, cues, z, options)
        slot = named_forecast(helpers, role, actual, code, cv)
        raw, branch = transitions(pooled, y, code, label, cv)
        joints, named = mixtures(mass, branch, slot, role)
        terms, truth, win = prices(cv, y, code, label, stock, raw, joints)
        np.testing.assert_allclose(win["first"], prior[p.PRIMARY])
        win["pair64_control"] = prior["pair_two_ready"]
        evaluate_scores(rows, z, frame, s, y, terms, truth, win, actual, named, code, label, raw, joints)
        examples(rows, z, frame, s, y, cues, label, code, actual, role, trades, killed, named, joints, terms)
        print(
            s,
            round(time.monotonic() - start, 1),
            {k: round(float(((q - y["win"]) ** 2).mean()), 6) for k, q in win.items()},
        )
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print(len(out), round(time.monotonic() - start, 1))


def study(world, frame, z, x, cols, y, stats, items):
    for dest in (FILE, REPORT):
        evaluate(world, (frame, z, x, y, stats, items), dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *j.weapons(pack[1], pack[2]))


if __name__ == "__main__":
    main()
