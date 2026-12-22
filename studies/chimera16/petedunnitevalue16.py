"""Petedunnite. Does the victim win their duel before help can land?

Jadeite development helper opportunities, repeated clocks. Across 64
ticks, Own requires the victim to gun-kill their original attacker
strictly before the chosen helper's first gunshot. Silence counts as
no shot through the deadline. Solo additionally requires no earlier or
same-tick allied gun damage on that attacker after query. Firing limits
to eventual discharges. Gone includes any attacker death before helper
gunfire. A false hit alert is not necessarily a missed shot. Named means
the chosen helper gun-damaged the attacker. Survive also requires the
victim still up at +64. Trade requires the attacker gun-kill the victim
and the helper gun-kill the attacker within 96 ticks and by +128. Death
is any victim death by +64. Round end censors later events.

Duel adds the victim's and attacker's reciprocal sight, movement, attack
clock, equipment and recent gun pressure. Wrong replaces the victim with
the chosen helper. Stale uses aim eight ticks earlier. State omits angles
and movement. Gated decomposes help, trade and round outcomes by Own vs
all other trajectories. Race combines independently forecast victim-kill
and helper-shot CDFs in eight-tick bins. Strict_race puts all same-bin
shots before kills, Loose_race puts them after. Race averages the two.
Reverse inverts the predicted within-window shot order distribution.
Training branches are mixed over held forecast probabilities.
Fresh drops the helper shot condition from Solo. Free demands no ally
shot at all after query through the victim kill. Success merges Own
and Named. These labels can describe multiple helpers on one duel.
 Log uses Esseneite's training-fold calibration. Subgroups
describe development only. First counts the first reading per round.
Alerts take the first crossing per round. Series intervals hold fitted
scores fixed. Results do not identify perception, intent or causal effects.
Two independent geometry builds and fits share a Jadeite opportunity
sample and one in-memory weapon extraction.
"""

import filecmp
import os
import time
from pathlib import Path

import arfvedsonitevalue16 as ar
import crocidolitevalue16 as c
import esseneitevalue16 as e
import hedenbergitevalue16 as h
import jadeitevalue16 as j
import numpy as np
import pandas as pd

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-petedunnitevalue.csv"
REPORT = c.OUT / "petedunnitevalue.csv"


def outcomes(z, y):
    n = len(z["r"])
    with np.load(c.OUT / "popfire-local.npz") as f:
        a, events = c.window(f["events"], z["r"], z["tick"] - 33, 161)
    _, ticks, actor, target, gun, kind, hp = events.T
    t = ticks - z["tick"][a]
    jslot = z["j"][a]
    v = z["v"][a]
    b = z["b"][a]

    def first(flag):
        pos = flag & (t > 0)
        out = np.full(n, 999)
        np.minimum.at(out, a[pos], t[pos])
        return out

    def recent(flag):
        ok = flag & (t <= 0)
        last = np.full(n, -999)
        np.maximum.at(last, a[ok], t[ok])
        return np.exp(last / 10)

    dead = kind == 1
    hit = (kind == 0) & (gun == 1) & (hp > 0)
    shot = (kind == 2) & (gun == 1)
    ours = first(shot & (actor == b))
    np.testing.assert_array_equal(np.where(ours <= 64, ours, 999), z["shot"])
    end = first(dead & (target == jslot))
    death = first(dead & (target == v))
    selfkill = first(dead & (actor == v) & (target == jslot) & (gun == 1))
    direct = first(dead & (actor == jslot) & (target == v) & (gun == 1))
    ally = (actor >= 0) & (actor // 5 == v // 5) & (actor != v)
    anyone = first(hit & ally & (target == jslot))
    allyshot = first(shot & ally)
    counter = first(dead & (actor == b) & (target == jslot) & (gun == 1))
    own = (selfkill <= 64) & (selfkill < z["shot"])
    gone = (end <= 64) & (end < z["shot"])
    y.update(
        own=own,
        solo=own & (selfkill < anyone),
        free=own & (selfkill < allyshot),
        gone=gone,
        own16=own & (selfkill <= 16),
        own32=own & (selfkill <= 32),
        firing=own & y["shot"],
        fresh=(selfkill <= 64) & (selfkill < anyone),
        return_kill=selfkill <= 64,
        trade=(direct < counter) & (counter <= 128) & (counter - direct <= 96),
        survive=y["named"] & (death > 64),
        death=death <= 64,
        success=own | y["named"],
    )
    assert not (y["named"] & gone).any()
    pressure = {}
    for name, person in (("v", v), ("b", b), ("j", jslot), ("w", jslot)):
        opponent = v if name == "j" else (b if name == "w" else jslot)
        pressure[name] = np.column_stack(
            [
                recent(shot & (actor == person)),
                recent(hit & (actor == person) & (target == opponent)),
                recent(hit & (actor == opponent) & (target == person)),
            ]
        )
    return pressure, dict(kill=selfkill, end=end, counter=counter, death=death, anyone=anyone)


def visibility(frame, z):
    r = np.arange(len(frame))
    cloud = h.clouds(frame)
    s = z["pos"][r, z["v"]]
    t = z["pos"][r, z["j"]]
    result = np.zeros((len(frame), 2))
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = h.rtcore_scene.EmbreeScene()
        mesh = h.TriangleMesh(scene, tri)
        for k, (u, v, tag) in enumerate(((s, t, "v"), (t, s, "j"))):
            x = u[ix]
            dest = v[ix, :3].copy()
            dest[:, 2] += 45 - 14 * v[ix, 11]
            smoke = h.obscured(cloud, ix, h.eye(x), dest)
            flash = (x[:, 14] > 8 / 64) & (x[:, 14] != z["old"][ix, z[tag][ix], 14])
            result[ix, k] = h.cast(scene, x, v[ix]).mean(1) * ~smoke * ~flash
        del mesh, scene, tri
    return result


def design(frame, z, x, cols, stats, items, pressure):
    r = np.arange(len(frame))
    timing = j.readiness(z, stats, items)
    bank = j.traces(frame, z)
    xx, idx = j.features(x, cols, z, timing, bank)
    base = xx[:, idx["ready"]]
    visibility_ = visibility(frame, z)
    active = {}
    for name in ("b", "v", "j"):
        active[name] = timing if name == "b" else j.readiness(dict(z, b=z[name]), stats, items)

    def features(key, target, ray, stale):
        a = z[key]
        b = z[target]
        p = z["pos"][r, a]
        q = z["pos"][r, b]
        old = z["old"][r, a]
        age = z["old"][r, b]
        clock = active[key]
        weapon = stats[r, a]
        ready = np.exp(-clock["delay"] / 12)
        axis = c.unit(q[:, :3] - p[:, :3])
        relative = ((q[:, :3] - age[:, :3]) - (p[:, :3] - old[:, :3])) / 30
        strafe = c.norm(np.cross(relative, axis))
        pace = c.norm(p[:, :3] - old[:, :3]) / 30
        cross = c.norm(np.cross((q[:, :3] - age[:, :3]) / 30, axis))
        near = np.exp(-c.norm(q[:, :3] - p[:, :3]) / 800)
        err = j.e.angles(p, q, h.face(old if stale else p))
        lock = np.exp(-err / 5)
        sharp = np.exp(-err / 1.6)
        first, contact, opposed = pressure["w" if key == "j" and target == "b" else key].T
        low = np.exp(-q[:, 5] / 42)
        state = np.column_stack(
            [
                p[:, 5] / 100,
                p[:, 8].clip(0, 30) / 30,
                clock["chosen"],
                ready,
                clock["role"] == 4,
                clock["role"] == 5,
                clock["role"] == 6,
                first,
                contact,
                opposed,
                clock["recent"],
                np.nan_to_num(weapon[:, 5]).clip(0, 10) / 10,
                (q[:, 5] <= 35),
                low,
                ready * low,
                first * low,
                contact * low,
                first * ready,
                near,
            ]
        )
        aim = np.column_stack(
            [
                lock,
                sharp,
                ray,
                ray * lock,
                ray * near,
                lock * low,
                ray * ready,
                ready * lock,
                sharp * ready,
                lock * ray * ready,
                lock * first,
                lock * contact,
                lock * ray * low,
                strafe,
                pace,
                cross,
                strafe * lock,
                cross * ray,
                pace * lock,
                near * lock,
            ]
        )
        return state, aim

    packed = [base]
    keys = {"ready": np.arange(base.shape[1])}
    for label in ("duel", "stale", "wrong"):
        tag = "b" if label == "wrong" else "v"
        l, rays = (bank["current"][:, 0], bank["opposite"][:, 0]) if label == "wrong" else visibility_.T
        a, b = features(tag, "j", l, label == "stale")
        d, f = features("j", tag, rays, label == "stale")
        block = np.column_stack([a, d, b, f])
        start = sum(p.shape[1] for p in packed)
        packed.append(block)
        keys[label] = np.r_[keys["ready"], start + np.arange(block.shape[1])]
        if label == "duel":
            keys["state"] = np.r_[keys["ready"], start + np.arange(a.shape[1] + d.shape[1])]
    return np.column_stack(packed).astype(float), keys


TASKS = (
    "own",
    "own16",
    "own32",
    "solo",
    "free",
    "gone",
    "firing",
    "return_kill",
    "fresh",
    "success",
    "named",
    "survive",
    "trade",
    "death",
    "win",
)


def predict(x, keys, y, cv, z, times):
    mat = np.column_stack([y[t] for t in TASKS])
    r = np.arange(len(x))
    bank = ar.fit(x, keys, mat, cv, r)
    for tag in ("ready", "duel", "state", "wrong", "stale"):
        bank["log_" + tag] = e.predict_logits(x[:, keys[tag]], mat, cv)
    chosen = {k: keys[k] for k in ("ready", "duel")}
    branch = y["own"]
    yes = ar.fit(x, chosen, mat, (cv[0] & branch, cv[1]), r)
    no = ar.fit(x, chosen, mat, (cv[0] & ~branch, cv[1]), r)
    for tag in chosen:
        prob = bank["log_" + tag][:, :1]
        bank["gate_" + tag] = prob * yes[tag] + (1 - prob) * no[tag]
    out = {topic: {k: p[:, i] for k, p in bank.items()} for i, topic in enumerate(TASKS)}
    bounds = np.arange(8, 65, 8)
    timeset = np.c_[times["kill"][:, None] <= bounds, z["shot"][:, None] <= bounds]
    curves = e.predict_logits(x[:, keys["duel"]], timeset, cv).reshape(len(x), 2, len(bounds))
    flow = np.diff(np.maximum.accumulate(curves, 2), axis=2, prepend=0)
    kill, fire = flow[:, 0], flow[:, 1]
    for tag, f in (("race", fire), ("reverse", fire[:, ::-1])):
        strict = 1 - np.cumsum(f, axis=1)
        out["own"][tag] = (kill * (strict + 0.5 * f)).sum(1)
        if tag == "race":
            out["own"]["strict_race"] = (kill * strict).sum(1)
            out["own"]["loose_race"] = (kill * (strict + f)).sum(1)
    return out


def profile(rows, frame, z, y):
    tasks = ("own", "solo", "free", "gone", "fresh", "named", "survive", "trade", "win")
    data = np.column_stack([y[t] for t in tasks])
    for name, mask in dict(
        all=np.ones(len(frame), bool),
        fired=y["shot"],
        silent=~y["shot"],
        fired_miss=y["shot"] & ~y["named"],
        own=y["own"],
        gone=y["gone"],
        solo=y["solo"],
        victim=y["return_kill"],
        miss=~y["named"],
        named=y["named"],
        trade=y["trade"],
    ).items():
        sub = data[mask]
        ci = c.intervals(frame.iloc[mask], np.ones(len(sub)), sub)
        for i, task in enumerate(tasks):
            rows.append(
                dict(
                    split="observed",
                    scope=name,
                    task=task,
                    model="rate",
                    n=len(sub),
                    rounds=len(np.unique(z["r"][mask])),
                    positive=sub[:, i].sum(),
                    observed=sub[:, i].mean(),
                    series_low=ci["series_low"][i],
                    series_high=ci["series_high"][i],
                )
            )


def alerts(rows, frame, z, y, raw, times):
    for task in ("named", "own"):
        tags = (
            ("ready", "duel", "log_ready", "log_duel", "gate_duel")
            if task == "named"
            else ("ready", "duel", "log_ready", "log_duel", "log_state")
        )
        for tag in tags:
            p = raw[task][tag]
            for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
                selected = np.flatnonzero(p >= cut)
                take = selected[np.unique(z["r"][selected], return_index=True)[1]]
                if len(take) < 10:
                    continue
                yes = y[task][take]
                neg = take[~yes]
                ci = c.intervals(frame.iloc[take], np.ones(len(take)), yes[:, None])
                hit = times["kill"] if task == "own" else z["fire"]
                rows.append(
                    dict(
                        split="alert",
                        scope="first",
                        task=task,
                        model=tag,
                        n=len(take),
                        cut=cut,
                        positive=yes.sum(),
                        miss=len(neg),
                        observed=yes.mean(),
                        forecast=p[take].mean(),
                        series_low=ci["series_low"][0],
                        series_high=ci["series_high"][0],
                        lead=np.median(hit[take[yes]]) / 64 if yes.any() else None,
                        miss_own=y["own"][neg].sum(),
                        miss_gone=y["gone"][neg].sum(),
                        miss_silent=(~y["shot"][neg]).sum(),
                        miss_help=y["named"][neg].sum(),
                    )
                )
    for name, mask in dict(
        own=y["own"], firing=y["firing"], solo=y["solo"], named=y["named"], trade=y["trade"], false_own=~y["own"]
    ).items():
        score = raw["named"]["ready"] if name in ("own", "firing", "solo") else raw["own"]["log_duel"]
        i = np.flatnonzero(mask)[score[mask].argmax()]
        row = frame.iloc[i]
        print(
            "case",
            name,
            row.pair,
            row["map"],
            row["round"],
            z["tick"][i],
            "JVB",
            z["j"][i],
            z["v"][i],
            z["b"][i],
            "shot hit kill other",
            z["shot"][i],
            z["fire"][i],
            times["kill"][i],
            times["anyone"][i],
            "p",
            *[
                round(raw[t][model][i], 4)
                for t, model in (("named", "ready"), ("named", "gate_duel"), ("own", "ready"), ("own", "log_duel"))
            ],
            "win",
            y["win"][i],
        )


def evaluate(world, frame, z, x, cols, y, stats, items, dest):
    start = time.monotonic()
    pressure, times = outcomes(z, y)
    xx, keys = design(frame, z, x, cols, stats, items, pressure)
    assert np.isfinite(xx).all()
    print("shape", xx.shape, round(time.monotonic() - start, 1), {k: y[k].sum().item() for k in TASKS})
    rows = []
    profile(rows, frame, z, y)
    for s, cv in ar.groups(world, dict(r=z["r"], frame=frame)):
        raw = predict(xx, keys, y, cv, z, times)
        print(s, round(time.monotonic() - start, 1))
        for task in TASKS:
            main = ["log_duel"]
            if task in ("own", "named", "solo", "gone", "trade", "win"):
                main.append("duel")
            if task in ("named", "survive", "trade", "win"):
                main.append("gate_duel")
            if task == "own":
                main.append("race")
            pred = raw[task]
            if task not in ("named", "survive", "trade", "win"):
                pred = {k: p for k, p in pred.items() if not k.startswith("gate_")}
            c.assess(rows, z, frame, s, task, y[task], pred, main)
        if s == "strict":
            alerts(rows, frame, z, y, raw, times)
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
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
