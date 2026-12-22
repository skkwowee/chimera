"""Bustamite. Which inventory matters in a wounded player's duel?

Jadeite development opportunities. Bare removes both team equipment
totals from Compact. Pair alone restores equipment, armor and the
>2898 indicator separately for victim and attacker. Eight alone instead
adds the sums of those three attributes for each team's other four
slots. Dead slots contribute zero. Joint includes both, Wrong reallocates
gear within team using a different survivor if possible. Lag freezes
both inventories 64 ticks before injury among query survivors. Victim and Attacker
restore one duelist each alongside Eight. Stock and Split reproduce
Schefferite's signed differences, which retained team equipment totals.

Casualty regressions share angle, geometry and recent shooting controls
without weapon clocks. Guns adds the current pair's active gun classes
and fire timers, using each role's own data. Peer substitutes allied
slots. Gun8 restores active weapons of the remaining eight instead.
Armed uses both. Wrong_armed changes the actor assignment, preserving
team totals. Direct logistic round fits omit geometry. Casualty models
use ridge regression. The strict +64-tick Pair and Else targets are
four-way death status and presence of any remaining-slot death on each
side respectively. Death labels include all causes to round end.
Loaded requires a gun with ammo that is not reloading. The readiness
proxy discounts loaded by exp(-delay/10), taking the larger of primary
and deploy timers in estimated ticks at the reading. Net is the sign of the difference in total losses.
Priced model names give the round context, casualty model, label and
horizon in ticks. The role-cost, role-armor and role-count controls
restore individual components alongside Eight.
Joint death and remaining-eight loss outcomes are priced in training.
Held mixtures use only forecast probabilities. These are observational
spectator estimates. No perception or causal effects are established.

Scores use single binary or summed multiclass Brier. First takes one
reading per round. Fixed-forecast series intervals exclude selection
and refit variability. Repeated readings overlap. Two independent builds
and scoring runs share one in-memory opportunity and weapon extraction.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import hedenbergitevalue16 as h
import jadeitevalue16 as j
import johannsenitevalue16 as jo
import numpy as np
import pandas as pd
import schefferitevalue16 as sc
from refugegrid16 import read
from riebeckitevalue16 import classes

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-bustamitevalue.csv"
REPORT = c.OUT / "bustamitevalue.csv"


def pre(z):
    g = read()
    idx = (g["r"] * 10**7 + g["tick"]) * 10 + g["j"]
    order = np.argsort(idx)
    key = (z["r"] * 10**7 + z["tick"] - z["age"]) * 10 + z["v"]
    row = order[np.searchsorted(idx[order], key)]
    np.testing.assert_array_equal(key, idx[row])
    np.testing.assert_array_equal(g["i"][row], z["j"])
    return g["x"][row, np.where(g["off"] == -64)[0][0]]


def losses(z, y):
    with np.load(c.OUT / "popfire-local.npz") as f:
        r, ev = c.window(f["events"], z["r"], z["tick"], 320)
    _, tick, _, to, _, kind, _ = ev.T
    n = len(z["r"])
    death = np.full((n, 10), 999)
    use = (kind == 1) & (to >= 0)
    np.minimum.at(death, (r[use], to[use]), tick[use] - z["tick"][r[use]])
    slots = np.arange(10)
    team = z["v"][:, None] // 5 == slots // 5
    other = (slots != z["v"][:, None]) & (slots != z["j"][:, None])
    for t in (64, 128, 320):
        fallen = (death <= t) & (z["pos"][:, :, 5] > 0)
        friend = (team & fallen & other).any(1)
        rival = (~team & fallen & other).any(1)
        y.update({"friend" + str(t): friend, "rival" + str(t): rival, "others" + str(t): friend & rival})
    return death


def geometry(z, pressure):
    r = np.arange(len(z["r"]))
    parts = []
    for name, tag in (("v", "j"), ("j", "v"), ("b", "j")):
        idx = z[name]
        now = z["pos"][r, idx]
        old = z["old"][r, idx]
        target = z["pos"][r, z[tag]]
        err = j.e.angles(now, target, h.face(now))
        lock = np.exp(-err / 6)
        d = c.norm(now[:, :3] - target[:, :3])
        pace = c.norm(now[:, :3] - old[:, :3])
        parts.extend([lock, np.exp(-d / 700), pace / 30, *pressure[name].T])
    return np.column_stack([*parts, z["exposure"], z["held"], z["flash"]])


def loadout(z, stats, items):
    raw = items.copy()
    raw[np.isin(items, ["p90", "pp-bizon", "m249", "negev", "sawed-off"])] = "mp9"
    role = classes(raw)
    loaded = (role >= 4) & (role <= 7) & (stats[:, :, 8] > 0) & (stats[:, :, 9] == 0)
    delay = np.maximum(
        np.nan_to_num(stats[:, :, 3] / 2 - stats[:, :, 0] * 64), np.nan_to_num((stats[:, :, 4] - stats[:, :, 0]) * 64)
    ).clip(0, 128)
    ready = loaded * np.exp(-delay / 10)
    return np.stack([role == 4, role == 5, role == 6, role == 7, loaded, ready], 2)


def designs(z, base, stats, items, pressure):
    pos = z["pos"]
    earlier = pre(z)
    live = pos[:, :, 5] > 0
    assert ((earlier[:, :, 5] > 0) | ~live).all()
    r = np.arange(len(pos))
    v, a = z["v"], z["j"]
    same = v[:, None] // 5 == np.arange(10) // 5
    sign = np.where(same, 1, -1) * live
    peer = c.rotate(live)
    pv, pa = peer[r, v], peer[r, a]
    bare = np.delete(base, [8, 9], axis=1)

    def inv(p):
        return np.stack([p[:, :, 7] / 4500, p[:, :, 7] > 2898, p[:, :, 6] / 100], axis=2) * live[:, :, None]

    gear = inv(pos)
    old = inv(earlier)
    extra = loadout(z, stats, items) * live[:, :, None]

    def components(g, s, t):
        rest = (np.arange(10) != s[:, None]) & (np.arange(10) != t[:, None])
        left = (g * (rest & same)[:, :, None]).sum(1)
        right = (g * (rest & ~same)[:, :, None]).sum(1)
        np.testing.assert_allclose(left + right + g[r, s] + g[r, t], g.sum(1), atol=1e-5)
        return g[r, s], g[r, t], np.c_[left, right]

    u, w, m = components(gear, v, a)
    pu, pw, pm = components(gear, pv, pa)
    eu, ew, em = components(old, v, a)
    power = jo.power(z, base)
    stock = np.c_[base, power[:, -2:]]
    delta = u - w
    split = np.c_[stock, delta[:, 1:]]
    joint = np.c_[bare, m, u, w]
    wrong = np.c_[bare, pm, pu, pw]
    mask_all = (v[:, None] != np.arange(10)) & (a[:, None] != np.arange(10))
    stock8 = np.column_stack([(sign * mask_all * gear[:, :, i]).sum(1) for i in (1, 2)])
    np.testing.assert_allclose(stock8 + delta[:, 1:], stock[:, -2:], atol=2e-6)
    guns = np.c_[joint, extra[r, v], extra[r, a]]
    gu, gw, gm = components(extra, v, a)
    bu, bw, bm = components(extra, pv, pa)
    gun8 = np.c_[joint, gm]
    armed = np.c_[gun8, gu, gw]
    wrong_armed = np.c_[wrong, bm, bu, bw]
    cheaper = np.c_[bare, m, delta]
    lag = np.c_[bare, em, eu, ew]
    gv = extra[r, v]
    ga = extra[r, a]
    tables = dict(
        bare=bare,
        compact=base,
        stock=stock,
        split=split,
        eight=np.c_[bare, m],
        pair=np.c_[bare, u, w],
        victim=np.c_[bare, m, u],
        attacker=np.c_[bare, m, w],
        joint=joint,
        wrong=wrong,
        lag=lag,
        guns=guns,
        gun8=gun8,
        armed=armed,
        wrong_armed=wrong_armed,
        peer=np.c_[joint, extra[r, pv], extra[r, pa]],
        cheap=cheaper,
        role_cost=np.c_[bare, m, u[:, 0], w[:, 0]],
        role_armor=np.c_[bare, m, u[:, 2], w[:, 2]],
        role_count=np.c_[bare, m, u[:, 1], w[:, 1]],
        prior=np.c_[bare, m, eu, ew],
        lag8=np.c_[bare, em, u, w],
        clock=np.c_[joint, gv[:, 5], ga[:, 5]],
        armored=np.c_[split, delta[:, 0]],
        wear=np.c_[joint, u[:, 2] - eu[:, 2], w[:, 2] - ew[:, 2]],
    )
    geo = geometry(z, pressure)
    flags = dict(
        exchange=(pv != v) & (pa != a),
        equal=base[:, 0] == base[:, 1],
        same_count=delta[:, 1] == 0,
        different=delta[:, 1] != 0,
        under=delta[:, 1] < 0,
        over=delta[:, 1] > 0,
        even=(base[:, 0] == base[:, 1]) & (stock[:, -2] == 0),
        balanced=(stock8[:, 0] == 0) & (np.abs(stock8[:, 1]) < 0.5),
        delay=(gv[:, 5] < 0.85) | (ga[:, 5] < 0.85),
    )
    return tables, geo, flags


def shared(tables, geo):
    parts = []
    lookup = {}
    keys = {}
    for name, arr in tables.items():
        take = []
        for col in np.column_stack([geo, arr]).astype(float).T:
            k = col.tobytes()
            if k not in lookup:
                lookup[k] = len(parts)
                parts.append(col)
            take.append(lookup[k])
        keys[name] = np.array(list(dict.fromkeys(take)))
    x = np.column_stack(parts)
    assert np.isfinite(x).all()
    return x, keys


def heads(mat, keys, y, cv):
    labels = ["own", "named", "trade", "win"]
    labels.extend(
        what + str(t)
        for t in (64, 128, 320)
        for what in ("victim", "attacker", "double", "friend", "rival", "others", "up", "down")
    )
    truth = np.column_stack([y[k] for k in labels])
    fitted = ar.fit(mat, keys, truth, cv, np.arange(len(mat)))
    out = {k: {name: p[:, i] for name, p in fitted.items()} for i, k in enumerate(labels)}
    for t in ("64", "128", "320"):
        for family, fields in (
            ("pair", ("victim", "attacker", "double")),
            ("else", ("friend", "rival", "others")),
            ("net", ("down", "up")),
        ):
            name = family + t
            a, b = fields[:2]
            code = y[a + t].astype(int) + 2 * y[b + t]
            y[name] = np.eye(4 if len(fields) == 3 else 3)[code]
            bank = {}
            for tag in keys:
                p, q = out[a + t][tag], out[b + t][tag]
                if len(fields) == 3:
                    both = out[fields[2] + t][tag].clip(np.maximum(0, p + q - 1), np.minimum(p, q))
                    bank[tag] = np.column_stack([1 - p - q + both, p - both, q - both, both])
                else:
                    total = np.maximum(p + q, 1)
                    bank[tag] = np.column_stack([1 - (p + q) / total, p / total, q / total])
                np.testing.assert_allclose(bank[tag].sum(1), 1, atol=1e-7)
            out[name] = bank
    return out


def pricing(cv, tables, y, stage):
    raw = sc.prices(cv, tables, y["win"])
    priced = {}
    for horizon in ("pair64", "else64", "net64", "pair128", "else128", "net128", "pair320", "else320", "net320"):
        code = y[horizon].argmax(1)
        states = np.eye(y[horizon].shape[1])[:, 1:]
        for tag in ("stock", "joint"):
            value = jo.table(cv, tables[tag], code, y["win"], states)
            for score in ("stock", "joint", "guns", "wrong"):
                if tag == "joint" and score not in ("joint", "guns"):
                    continue
                label = tag + "_" + score + "_" + horizon
                priced[label] = (value * stage[horizon][score]).sum(1)
    return raw, priced


STANDARD = (
    "bare",
    "compact",
    "stock",
    "split",
    "eight",
    "pair",
    "victim",
    "attacker",
    "joint",
    "wrong",
    "lag",
    "guns",
    "peer",
    "clock",
    "cheap",
    "gun8",
    "armed",
    "wrong_armed",
    "role_cost",
    "role_armor",
    "role_count",
    "prior",
    "lag8",
    "wear",
)
MAIN = (
    "victim64",
    "attacker64",
    "pair64",
    "else64",
    "net64",
    "pair128",
    "else128",
    "net128",
    "pair320",
    "else320",
    "net320",
    "trade",
    "own",
    "named",
)


def report(rows, frame, z, y, split, stage, win, priced, flags):
    c.assess(rows, z, frame, split, "win", y["win"], win, ["stock", "split", "joint", "guns", "armed"])
    selected = {name: win[name] for name in ("stock", "joint", "split", "guns")}
    selected.update(priced)
    c.assess(rows, z, frame, split, "priced", y["win"], selected, ["stock", "stock_guns_pair64"])
    for task in MAIN:
        primary = ["joint", "guns"] if task in ("victim64", "attacker64", "pair64", "else64", "net64") else ["joint"]
        if task in ("pair64", "else64"):
            primary.append("armed")
        names = (
            STANDARD
            if task in ("victim64", "attacker64", "pair64", "else64")
            else ("bare", "stock", "eight", "pair", "joint", "wrong", "lag", "guns", "armed")
        )
        c.assess(rows, z, frame, split, task, y[task], {k: stage[task][k] for k in names}, primary)
    if split != "strict":
        return
    for task in ("win", "pair64", "else64", "net64"):
        bank = win if task == "win" else stage[task]
        for key, m in flags.items():
            if m.sum() < 30:
                continue
            reduced = {k: bank[k][m] for k in ("stock", "eight", "joint", "wrong", "guns", "split")}
            c.assess(rows, dict(r=z["r"][m]), frame.iloc[m], "slice", task + "_" + key, y[task][m], reduced, ["joint"])


def example(frame, z, y, stage, win, times):
    for task in ("victim64", "attacker64", "win"):
        raw = win if task == "win" else stage[task]
        shift = raw["joint"] - raw["eight"]
        for correct in (True, False):
            m = ((shift > 0) == y[task]) == correct
            i = np.flatnonzero(m)[np.abs(shift[m]).argmax()]
            v, j = z["v"][i], z["j"][i]
            who = frame.iloc[i]
            print(
                "case",
                task,
                correct,
                who.pair,
                who["map"],
                who["round"],
                z["tick"][i],
                "v j",
                v,
                j,
                "hp armor value",
                z["pos"][i, [v, j], 5:8].astype(int).ravel(),
                "death",
                times["death"][i],
                times["end"][i],
                "p",
                *[round(raw[t][i], 3) for t in ("stock", "eight", "joint", "wrong", "guns")],
                "win",
                y["win"][i],
            )


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    pressure, times, _ = jo.outcomes(z, y)
    losses(z, y)
    tables, geo, flags = designs(z, x[:, :13], stats, items, pressure)
    mat, keys = shared(tables, geo)
    rows = []
    print("built", mat.shape, round(time.monotonic() - start, 1))
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        stage = heads(mat, keys, y, cv)
        win, priced = pricing(cv, tables, y, stage)
        report(rows, frame, z, y, s, stage, win, priced, flags)
        print(
            s,
            round(time.monotonic() - start, 1),
            {k: round(float(np.mean((p - y["win"]) ** 2)), 6) for k, p in win.items()},
        )
        if s == "strict":
            example(frame, z, y, stage, win, times)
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
