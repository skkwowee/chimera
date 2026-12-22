"""Johannsenite. Price competing self-defense and helper clocks.

The same Jadeite windows and raw weapon inputs as Petedunnite. Own
means victim gun-kills attacker before this helper fires in 64 ticks.
Help is gun damage by this helper to that attacker through tick 64.
These branches are disjoint. Other covers the remainder. The timing
model forecasts cumulative victim-kill and helper-shot probabilities
every eight ticks, takes their independent ordering probability with
half credit for same-bin ties and multiplies the held remaining mass by
a conditional help probability. Reverse flips the predicted within-
window helper shot distribution. Class uses a direct Own forecast.

Two subsequent outcome partitions are examined at 64, 128 and 320 ticks.
Pair describes deaths of the victim, attacker, both or neither. Balance
describes the sign of all live side loss differences. For each branch,
fit those probabilities only on training examples in the branch. For
Pair constrain joint probabilities to both marginals, forcing the
attacker dead under Own. Integrate conditional round probabilities from
a training-only logistic model of query state, branch, result and their
interaction. Marginal omits the branch entirely. Pooled fits prices of
results alone but integrates the branch-specific distributions. Direct
round regression and the earlier Jadeite and Enstatite prices provide
references. Equipped adds five side differences covering health-weighted
equipment, active duel strength, nearby allied strength, armor and count
of expensive loadouts. Kit is the corresponding direct logistic model.
Models receive no future observations as predictors.

State, Wrong and Stale follow Petedunnite's substitutions. Series
intervals resample fixed predictions. First is one reading per round.
Overlapping readings, exploratory choice and censoring at round end
limit inference. These are spectator forecasts, not causal attribution
or player perception. Calibration and examples refer to Pair at 128 ticks. Two geometry rebuilds and independent scoring
runs share one in-memory extraction of opportunities and raw weapons.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import enstatitevalue16 as en
import esseneitevalue16 as e
import jadeitevalue16 as j
import numpy as np
import pandas as pd
import petedunnitevalue16 as p
from diopsidevalue16 import logistic
from scipy.special import expit

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-johannsenitevalue.csv"
REPORT = c.OUT / "johannsenitevalue.csv"
HORIZONS = (64, 128, 320)
CODES = ("duel", "ready", "state", "stale", "wrong")


def outcomes(z, y):
    pressure, times = p.outcomes(z, y)
    n = len(z["r"])
    with np.load(c.OUT / "popfire-local.npz") as f:
        ix, events = c.window(f["events"], z["r"], z["tick"], 320)
    _, when, _, target, _, kind, _ = events.T
    died = (kind == 1) & (target >= 0)
    death = np.full((n, 10), 999)
    np.minimum.at(death, (ix[died], target[died]), when[died] - z["tick"][ix[died]])
    r = np.arange(n)
    np.testing.assert_array_equal(death[r, z["v"]] <= 64, y["death"])
    np.testing.assert_array_equal(y["death"], y["dead"])
    live = z["pos"][:, :, 5] > 0
    friend = np.arange(10) // 5 == z["v"][:, None] // 5
    idx = y["dead"].astype(int) + 2 * y["ally"]
    y.update(both=y["dead"] & y["ally"])
    y.update({"cell" + str(i): (idx == i) & y["swing"] for i in range(4)})
    for t in HORIZONS:
        casualties = live & (death <= t)
        v = casualties[r, z["v"]]
        a = casualties[r, z["j"]]
        advantage = (casualties * ~friend).sum(1) - (casualties * friend).sum(1)
        assert (a >= y["own"]).all()
        y.update(
            {
                "victim" + str(t): v,
                "attacker" + str(t): a,
                "double" + str(t): a & v,
                "up" + str(t): advantage > 0,
                "down" + str(t): advantage < 0,
            }
        )
    bins = np.arange(8, 65, 8)
    return pressure, times, np.c_[times["kill"][:, None] <= bins, z["shot"][:, None] <= bins]


def competition(raw, variant):
    order = np.maximum.accumulate(raw.reshape(len(raw), 2, 8), 2)
    mass = np.diff(order, axis=2, prepend=0)
    kill, fire = mass[:, 0], mass[:, 1]
    if variant == "reverse":
        fire = fire[:, ::-1]
    return (kill * (1 - np.cumsum(fire, axis=1) + fire / 2)).sum(1)


def summarize(x, keys, y, clock, cv):
    n = np.arange(len(x))
    names = list(y)
    forced = np.column_stack(list(y.values()))
    bank = ar.fit(x, keys, forced, cv, n)
    direct = {k: {tag: arr[:, i] for i, tag in enumerate(names)} for k, arr in bank.items()}
    variables = ["own", "win", "named", "trade", "death"]
    variables.extend(key + str(t) for t in HORIZONS for key in ("victim", "attacker", "double", "up", "down"))
    mat = np.c_[np.column_stack([y[tag] for tag in variables]), clock]
    estimate = {}
    for key in CODES:
        pred = e.predict_logits(x[:, keys[key]], mat, cv)
        estimate[key] = {tag: pred[:, i] for i, tag in enumerate(variables)}
        estimate[key]["clock"] = competition(pred[:, len(variables) :], "clock")
        estimate[key]["reverse"] = competition(pred[:, len(variables) :], "reverse")
    labels = [key + str(t) for t in HORIZONS for key in ("victim", "attacker", "double", "up", "down")]
    group = np.where(y["own"], 0, np.where(y["named"], 1, 2))
    assert not (y["own"] & y["named"]).any()
    branches = []
    for i in range(3):
        fit = ar.fit(x, keys, np.column_stack([y[t] for t in labels]), (cv[0] & (group == i), cv[1]), n)
        branches.append({key: {name: q[:, a] for a, name in enumerate(labels)} for key, q in fit.items()})
    help_ = ar.fit(x, keys, y["named"][:, None], (cv[0] & ~y["own"], cv[1]), n)
    gate = {}
    for code in (*CODES, "reverse", "class"):
        flag = "duel" if code in ("reverse", "class") else code
        name = {"reverse": "reverse", "class": "own"}.get(code, "clock")
        own = estimate[flag][name]
        hit = (1 - own) * help_[flag][:, 0]
        gate[code] = np.column_stack([own, hit, 1 - own - hit])
    return direct, estimate, branches, gate, group


def distribution(data, t, kind, override=False):
    if kind == "pair":
        first = data["victim" + str(t)]
        second = data["attacker" + str(t)]
        if override:
            second = np.ones(len(first))
        both = data["double" + str(t)].clip(np.maximum(0, first + second - 1), np.minimum(first, second))
        return np.column_stack([1 - first - second + both, first - both, second - both, both])
    up = data["up" + str(t)]
    down = data["down" + str(t)]
    scale = np.maximum(1, up + down)
    return np.column_stack([1 - (up + down) / scale, down / scale, up / scale])


def label(y, t, kind):
    a = "victim" if kind == "pair" else "down"
    b = "attacker" if kind == "pair" else "up"
    return y[a + str(t)].astype(int) + 2 * y[b + str(t)]


def table(cv, base, observed, win, state):
    out = np.full((len(base), len(state)), np.nan)
    design = np.column_stack([base, state[observed]])
    for train, test in zip(*cv, strict=True):
        x = design[train]
        mean = x.mean(0)
        scale = x.std(0).clip(0.2)
        beta = logistic(np.c_[np.ones(train.sum()), (x - mean) / scale], win[train].astype(float), 40)
        coef = beta[1:] / scale
        loc = beta[0] - mean @ coef + base[test] @ coef[: base.shape[1]]
        out[test] = expit(loc[:, None] + state @ coef[base.shape[1] :])
    assert np.isfinite(out).all()
    return out


def price(cv, base, y, t, kind, direct, estimate, branches, gates, group):
    count = 4 if kind == "pair" else 3
    result = label(y, t, kind)
    main = np.eye(count)[:, 1:]
    state = np.repeat(np.eye(3)[:, :2], count, axis=0)
    block = np.tile(main, (3, 1))
    joint = np.column_stack([block, state, block * state[:, 0, None], block * state[:, 1, None]])
    plain = table(cv, base, result, y["win"], main)
    price = table(cv, base, group * count + result, y["win"], joint)
    win = {}
    probs = {}
    for code, gate in gates.items():
        source = "duel" if code in ("class", "reverse") else code
        cond = [distribution(branch[source], t, kind, kind == "pair" and i == 0) for i, branch in enumerate(branches)]
        weights = np.stack(cond, axis=1) * gate[:, :, None]
        assert weights.min() >= -1e-7
        np.testing.assert_allclose(weights.sum((1, 2)), 1)
        win[code] = (price * weights.reshape(len(gate), -1)).sum(1)
        probs[code] = weights.sum(1)
        if code == "duel":
            win["pooled"] = (plain * probs[code]).sum(1)
            win["role_only"] = (table(cv, base, group, y["win"], np.eye(3)[:, :2]) * gate).sum(1)
    for name, data in (("marginal", direct["duel"]), ("calibrated", estimate["duel"]), ("simple", direct["ready"])):
        probs[name] = distribution(data, t, kind)
        win[name] = (plain * probs[name]).sum(1)
    return win, probs, np.eye(count)[result]


def shared(cv, x, y, direct, estimate):
    codes = {"ray": "ready", "next": "duel", "wrong": "wrong", "control": "state"}
    raw = {task: {k: direct[src][task] for k, src in codes.items()} for task in direct["ready"]}
    en.prices(cv, x, y, raw)
    out = {k: v for k, v in raw["win"].items() if k not in codes}
    out.update({"direct_" + k: q["win"] for k, q in direct.items()})
    out.update({"log_" + k: q["win"] for k, q in estimate.items()})
    return {
        k: v
        for k, v in out.items()
        if k in ("direct_duel", "direct_ready", "log_duel", "compact", "motion", "motion_next", "damage", "death")
    }


def calibration(rows, frame, z, y, out):
    for model, pred in out.items():
        if model not in (
            "motion",
            "motion_next",
            "compact",
            "duel",
            "marginal",
            "calibrated",
            "class",
            "reverse",
            "direct_duel",
        ):
            continue
        for lo, hi in ((0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.01)):
            sub = (pred >= lo) & (pred < hi)
            if sub.sum() < 8:
                continue
            ci = c.intervals(frame.iloc[sub], np.ones(sub.sum()), y["win"][sub, None])
            rows.append(
                dict(
                    split="calibration",
                    scope=str(lo),
                    task="win",
                    model=model,
                    n=sub.sum(),
                    forecast=pred[sub].mean(),
                    observed=y["win"][sub].mean(),
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )


def examples(frame, z, y, probs, gate, times):
    shift = probs["duel"] - probs["motion"]
    benefit = shift * (y["win"].astype(int) * 2 - 1)
    for key in ("own", "named", "trade"):
        for ok in (True, False):
            subset = y[key] & ((benefit > 0) == ok)
            if subset.sum() == 0:
                continue
            i = np.flatnonzero(subset)[np.abs(shift[subset]).argmax()]
            f = frame.iloc[i]
            print(
                "case",
                key,
                ok,
                f.pair,
                f["map"],
                f["round"],
                z["tick"][i],
                "jvb",
                z["j"][i],
                z["v"][i],
                z["b"][i],
                "kill shot hit loss trade",
                times["kill"][i],
                z["shot"][i],
                z["fire"][i],
                times["death"][i],
                times["counter"][i],
                "P",
                *[round(probs[k][i], 3) for k in ("direct_duel", "motion", "marginal", "duel", "reverse")],
                "gate",
                gate[i].round(3),
                "win",
                y["win"][i],
            )


def power(z, base):
    # Approximate equipment retained if participants finish the duel.
    r = np.arange(len(base))
    pos = z["pos"]
    alive = pos[:, :, 5] > 0
    friends = z["v"][:, None] // 5 == np.arange(10) // 5
    sign = (2 * friends.astype(float) - 1) * alive
    hp = (pos[:, :, 5] / 100).clip(0, 1)
    gear = (pos[:, :, 7] / 4600).clip(0, 1)
    armor = (pos[:, :, 6] / 100).clip(0, 1)
    distance = c.norm(pos[:, :, :3] - pos[r, z["j"], None, :3])
    center = np.exp(-distance / 700)
    role = (np.arange(10)[None, :] == z["v"][:, None]) | (np.arange(10)[None, :] == z["j"][:, None])
    combat = (0.45 + 0.55 * hp) * (0.38 + 0.62 * gear)
    margin = (combat * sign).sum(1)
    exposed = (sign * role * combat).sum(1)
    coverage = (combat * sign * center * ~role).sum(1)
    richer = sign * (gear > 0.63)
    strength = np.column_stack([margin, exposed, coverage, richer.sum(1), (armor * sign).sum(1)])
    return np.column_stack([base, strength])


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    pressure, times, clock = outcomes(z, y)
    xx, keys = p.design(frame, z, x, cols, stats, items, pressure)
    assert np.isfinite(xx).all()
    base = xx[:, :13]
    kit = power(z, base)
    print("built", xx.shape, round(time.monotonic() - start, 1))
    rows = []
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        direct, estimate, branches, gates, group = summarize(xx, keys, y, clock, cv)
        core = shared(cv, xx, y, direct, estimate)
        core["kit"] = table(cv, kit, np.zeros(len(x), int), y["win"], np.empty((1, 0)))[:, 0]
        for idx, task in enumerate(("own", "named")):
            pred = {code: gate[:, idx] for code, gate in gates.items()}
            pred.update({"direct_" + code: direct[code][task] for code in CODES})
            c.assess(rows, z, frame, s, task, y[task], pred, ["duel"])
        winners = {}
        for t in HORIZONS:
            for partition in ("pair", "balance"):
                value, forecast, truth = price(cv, base, y, t, partition, direct, estimate, branches, gates, group)
                rich, _, _ = price(cv, kit, y, t, partition, direct, estimate, branches, gates, group)
                name = partition + str(t)
                value.update(equipped=rich["duel"], kit_pooled=rich["pooled"], kit_base=rich["marginal"])
                value.update(core)
                c.assess(rows, z, frame, s, name, truth, forecast, ["duel"])
                c.assess(rows, z, frame, s, "win_" + name, y["win"], value, ["duel", "equipped", "marginal"])
                winners[name] = value
                if s == "strict":
                    print(
                        name, "scores", {key: round(float(np.mean((p - y["win"]) ** 2)), 6) for key, p in value.items()}
                    )
        if s == "strict":
            output = winners["pair128"]
            calibration(rows, frame, z, y, output)
            examples(frame, z, y, output, gates["duel"], times)
        print(s, round(time.monotonic() - start, 1))
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref"]).any()
    out.to_csv(dest, index=False, float_format="%.9f")
    print("time", round(time.monotonic() - start, 1), len(out))


def study(world, frame, z, x, cols, y, stats, items):
    for dest in (FILE, REPORT):
        evaluate(
            world,
            frame.copy(),
            {k: v.copy() for k, v in z.items()},
            x.copy(),
            cols,
            y.copy(),
            stats.copy(),
            items.copy(),
            dest,
        )
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = j.sample()
    study(*pack, *j.weapons(pack[1], pack[2]))


if __name__ == "__main__":
    main()
