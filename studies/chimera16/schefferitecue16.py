"""Schefferite. Is the rival aiming at the killer behind cover or smoke?

Spectator, development only. Use Petedunnite's first missed gun report
per prior opposing kill 1..16 ticks earlier, while the shooter survives.
Issue at end of the miss using poses at most eight ticks old with known
deaths removed. Predict another opposing kill by the shooter and any
death within 64 ticks, stopping at round end and keeping short rounds.
Joint sums four squared errors. Survive is a kill without death. Take
means opposing gun damage received. Early means Take in 16 ticks.

Activity is Johannsenite Paired with all opponents' incoming alignment,
distance, fire and gun damage. Near is its simpler same-opponent
distance and angle benchmark. Plain adds static head, torso and two
shoulder rays from each living rival's estimated eye to the shooter.
Use open rival count, maximum proximity, alignment, their same-rival
product and that product weighted by open ray fraction. Line also
requires each ray to miss all active smoke ellipsoids per Startcover.
Both retains both versions. Flash adds open pressure from rivals with
positive pose flash duration to Line. All are imperfect opportunities.
No actual perception, intention or causal effects inferred. Ignore
dynamic obstacles, smoke holes, wall penetration and other players'
bodies. The static map may differ from the played version.

Rotate cycles Line's visibility within living rivals with counts intact.
Lag changes Line's pose and smoke to 8..24 ticks before the observed pose
with present eligibility, aim and distances unchanged. Fall back to Line
when missing. Fixed probes change only scoring inputs. Late shifts just
the smoke feed back 32 ticks. Change adds openings and closures since Lag.
Placebo swaps past visibility within surviving rivals for this extension.
All but Fixed probes refit. Teams and Maps use the reduced model list.

Strongest rival maximizes incoming alignment times proximity before ray
checks. Open, Smoke and Wall refer to their Line clear, Plain clear only,
and Plain blocked. Any_smoke marks any rival losing its last line to
smoke. Source is opposing gun damage by the strongest rival on the
first incoming damage tick in the horizon, including ties. Matched
compares observed rates, open minus covered, greedy same-series pairs
in distinct rounds without round reuse, same strongest rival recent
fire flag, no more than .16 apart in proximity, .15 apart in incoming
alignment and 40 HP apart for the shooter. Rebuild matches separately
for each comparison. Associations are subject to residual confounding.

Use Johannsenite conditional joint forecasts and price round victory by
integrating all forecast branches in a shared resource model. Direct
predicts shooter-side victory from each model's inputs. Strict excludes
teams, event and map. Teams allows same map. Maps omits map only. First
takes the earliest eligible clock per round. Other clocks can overlap.
Brier gains favor second model. Series intervals use 10,000 resamples
with forecasts and matches fixed, unadjusted. Calibration and alarms give
forecast and observed rates. Use the highest probability on the first
alarm tick per round, median lead in seconds at 64 Hz on true alerts.
Thresholds, subgroup tests and replay examples are exploratory.
"""

from pathlib import Path

import johannsenitecue16 as j
import numpy as np
import pandas as pd
from johannsenitecue16 import development, e, g, k, m, p, position
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def poses(b):
    r, t, u = b["r"], b["t"], b["actor"]
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        keys = f["r"] * 10**7 + f["tick"]
        stamp = r * 10**7 + t
        a = np.searchsorted(keys, stamp, side="right") - 1
        off = f["off"]
        d = stamp - keys[a]
        h = np.searchsorted(off, d, side="right") - 1
        age = d - off[h]
        assert (a >= 0).all() and ((age >= 0) & (age <= 8)).all()
        assert np.array_equal(f["r"][a], r)
        start = f["start"][a]
        earlier = np.searchsorted(off, off[h] - 8, side="right") - 1
        lag = off[h] - off[earlier]
        values = f["x"]
        x = values[a, h]
        past = values[a, earlier]
    who = np.arange(10)[None, :]
    dst = (100 * r[:, None] + who) * 10**7 + t[:, None]
    death = k.events()["dead"]
    ii = np.searchsorted(death, dst, side="right") - 1
    alive = (x[:, :, 5] > 0) & ((ii < 0) | (dst - death[ii.clip(0)] > age[:, None]))
    rival = alive & (u[:, None] // 5 != who // 5)
    assert np.array_equal(~rival.any(1), b["none"])
    ok = (earlier >= 0) & (lag >= 8) & (lag <= 24) & ~np.any(alive & (past[:, :, 5] <= 0), axis=1)
    past[~ok] = x[~ok]
    b.update(ok=ok, pose_age=age, pose_lag=np.where(ok, lag, 0))
    return x, past, rival, start


def clouds_at(b, start, delay):
    f = b["frame"].copy()
    f["seconds"] = (b["t"] - delay - start) / 64
    return clouds(f)


def rays(b, x, past, rival, start):
    eye = np.stack([x[:, :, :3], past[:, :, :3]], axis=0)
    body = eye.copy()
    crouch = np.stack([x[:, :, 11], past[:, :, 11]], axis=0)
    eye[:, :, :, 2] += 64 - 18 * crouch
    body[:, :, :, 2] += 45 - 14 * crouch
    current = clouds_at(b, start, 0)
    earlier = clouds_at(b, start, b["pose_age"] + b["pose_lag"])
    late = clouds_at(b, start, 32)
    n = len(x)
    result = np.zeros((4, n, 10, 4), bool)
    for name, ix in b["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, u = np.where(rival[ix])
        r = ix[row]
        actor = b["actor"][r]
        for h, bank in enumerate((current, earlier)):
            src = eye[h, r, u]
            dst = body[h, r, actor]
            delta = dst - src
            offset = np.stack([-delta[:, 1], delta[:, 0], np.zeros(len(r), "f")], axis=1)
            offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(1)
            for col, end in enumerate((dst, eye[h, r, actor], dst + offset, dst - offset)):
                opened = clear(scene, src, end)
                if h == 0:
                    result[0, r, u, col] = opened
                    result[3, r, u, col] = opened & ~obscured(late, r, src, end)
                result[h + 1, r, u, col] = opened & ~obscured(bank, r, src, end)
        del mesh, scene, tri
    result[2, ~b["ok"]] = result[1, ~b["ok"]]
    assert not np.any(result[1] & ~result[0])
    return result


def dataset(b):
    ref = j.inputs(b)
    x, past, rival, start = poses(b)
    wall, clear_now, prior, delayed = rays(b, x, past, rival, start)
    u = b["actor"]
    n = len(u)
    ids = np.arange(n)
    pos, view = position(x[:, None], 0)
    vector = pos[ids, u, None, :] - pos
    vector[:, :, 2] -= 16
    dist = np.linalg.norm(vector, axis=2).clip(1)
    deg = np.degrees(np.arccos(((vector * view).sum(2) / dist).clip(-1, 1)))
    danger = np.exp(-deg / 6)
    # Johannsenite proximity uses the shooter's offset to the rival.
    reverse = pos - pos[ids, u, None, :]
    reverse[:, :, 2] -= 16
    close = np.exp(-np.linalg.norm(reverse, axis=2).clip(1) / 700)
    rate = danger * close
    strongest = np.where(rival, rate, -1).argmax(1)

    def best(v):
        return np.where(rival, v, 0).max(1)

    np.testing.assert_allclose(best(rate), ref["near"][:, -1], rtol=1e-5)
    clock = k.events()
    source = (100 * b["r"] + strongest * 10 + u) * 10**7 + b["t"]
    hit = p.forward(clock, source, "pair")
    first = b["events"][:, 1]
    from_best = (hit == first) & (hit <= 64)
    assert not np.any(b["none"] & from_best)
    shots = clock["shot"]
    tick = (100 * b["r"] + strongest) * 10**7 + b["t"]
    place = np.searchsorted(shots, tick, side="right") - 1
    recent = (place >= 0) & (tick - shots[place.clip(0)] <= 16)
    b.update(
        source=from_best,
        incoming=danger[ids, strongest],
        proximity=close[ids, strongest],
        recent=recent,
        health=x[ids, u, 5],
    )
    count = rival.sum(1)
    order = np.argsort(~rival, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    peer = order[ids[:, None], (rank - 1) % count[:, None].clip(1)]
    rotate = clear_now[ids[:, None], peer] & rival[:, :, None]
    np.testing.assert_array_equal(rotate.sum(1), clear_now.sum(1))
    can = clear_now.any(2)
    blocked = ~wall.any(2) & rival
    smoke = wall.any(2) & ~can
    old = prior.any(2)
    pulse = can != old
    b.update(
        anylane=can.any(1),
        smoke=smoke.any(1),
        opened=(can & ~old).any(1),
        closed=(~can & old).any(1),
        changed=pulse.any(1),
        strong=strongest,
        strength=best(rate),
        haswall=blocked[ids, strongest],
        hassmoke=smoke[ids, strongest],
        haslane=can[ids, strongest],
        oldlane=old[ids, strongest],
        timing=(can != delayed.any(2)).any(1),
        body=clear_now[ids, strongest, 0],
        flash=((x[:, :, 14] > 0) & rival & can).any(1),
    )
    print(
        "rays",
        rival.sum(),
        "wall",
        wall.any(2).sum(),
        "smoke",
        smoke.sum(),
        "timing",
        b["timing"].sum(),
        "open",
        b["opened"].sum(),
        "closed",
        b["closed"].sum(),
        "before",
        b["ok"].sum(),
        "flash",
        b["flash"].sum(),
        flush=True,
    )
    for key in ("anylane", "haslane", "hassmoke", "haswall", "smoke", "timing", "changed"):
        q = b[key]
        if q.any():
            print(key, q.sum(), b["y"][q].sum(0), (b["events"][q, 1] <= 16).sum(), flush=True)

    raw = ref["paired"]

    def lane(lines):
        opened = lines.any(2)
        return np.c_[
            opened.sum(1), best(close * opened), best(danger * opened), best(rate * opened), best(rate * lines.mean(2))
        ]

    switch = np.c_[
        best(rate * (can & ~old)),
        best(rate * (~can & old)),
        best(close * (can & ~old)),
        best(close * (~can & old)),
        (can & ~old).sum(1),
        (~can & old).sum(1),
    ]
    flip = prior[ids[:, None], peer] & rival[:, :, None]
    other = flip.any(2)
    placebo = np.c_[
        best(rate * (can & ~other)),
        best(rate * (~can & other)),
        best(close * (can & ~other)),
        best(close * (~can & other)),
        (can & ~other).sum(1),
        (~can & other).sum(1),
    ]
    return dict(
        resources=ref["resources"],
        threat=ref["threat"],
        activity=raw,
        near=ref["near"],
        plain=np.c_[raw, lane(wall)],
        line=np.c_[raw, lane(clear_now)],
        rotate=np.c_[raw, lane(rotate)],
        lag=np.c_[raw, lane(prior)],
        late=np.c_[raw, lane(delayed)],
        both=np.c_[raw, lane(wall), lane(clear_now)],
        change=np.c_[raw, lane(clear_now), switch],
        placebo=np.c_[raw, lane(clear_now), placebo],
        flash=np.c_[raw, lane(clear_now), best(rate * can * (x[:, :, 14] > 0)), best(close * can * (x[:, :, 14] > 0))],
    )


def matches(rows, b, covered, tag):
    series = b["frame"].series.to_numpy()
    a = b["incoming"]
    w = b["proximity"]
    hp = b["health"]
    r = b["r"]
    first = []
    second = []
    taken = set()
    for i in np.flatnonzero(covered):
        if r[i] in taken:
            continue
        eligible = b["haslane"] & (series == series[i]) & (r != r[i]) & (b["recent"] == b["recent"][i])
        da = np.abs(a - a[i])
        dw = np.abs(w - w[i])
        dh = np.abs(hp - hp[i])
        ok = np.flatnonzero(eligible & (da <= 0.15) & (dw <= 0.16) & (dh <= 40))
        dist = da[ok] / 0.15 + dw[ok] / 0.16 + dh[ok] / 40
        for q in ok[np.argsort(dist, kind="stable")]:
            if r[q] in taken:
                continue
            taken.update((r[q], r[i]))
            first.append(q)
            second.append(i)
            break
    assert len(taken) == len(first) * 2
    data = np.c_[a, w, hp, b["y"][:, 1], b["events"][:, 1] <= 16, b["source"], b["y"][:, 2:]]
    g.summarize(
        rows,
        b["frame"].iloc[first],
        "matched",
        "strict",
        tag,
        "open_minus_covered",
        ["incoming", "proximity", "health", "take", "early", "source", "kill", "death", "win"],
        data[first],
        data[second],
    )


def replay(b, label, k0, one, two):
    f = b["frame"].iloc[k0]
    status = "open" if b["haslane"][k0] else "smoke" if b["hassmoke"][k0] else "wall"
    print(
        "replay",
        label,
        f.series,
        f.demo,
        f["round"],
        b["t"][k0],
        g.slot(b["actor"][k0]),
        "strong",
        g.slot(b["strong"][k0]),
        status,
        "prior open",
        b["oldlane"][k0],
        "source",
        b["source"][k0],
        "age",
        b["pose_age"][k0],
        "give/take/kill/death",
        b["events"][k0],
        "win",
        int(b["y"][k0, 4]),
        "risks",
        round(float(one[k0]), 5),
        round(float(two[k0]), 5),
        flush=True,
    )


def alarms(rows, b, name, preds, targets, ref):
    for label, col, cut, event in (("death", 1, 0.3, 3), ("early", 3, 0.3, 1), ("survive", 4, 0.15, 2)):
        pr = preds[:, col]
        idx = e.first_crossing(b, pr, cut)
        if not len(idx):
            continue
        hit = targets[idx, col] > 0.5
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="round",
                design=name,
                endpoint=label,
                n=len(idx),
                one=pr[idx].mean(),
                two=hit.mean(),
                threshold=cut,
                hits=hit.sum(),
                rounds=len(np.unique(b["r"])),
                median_s=np.median(b["events"][idx[hit], event]) / 64 if hit.any() else np.nan,
            )
        )
        if name == "both":
            for flag, mask in (("hit", hit), ("false", ~hit)):
                seq = idx[mask]
                if not len(seq):
                    continue
                q = seq[np.argmax((pr - ref[:, col])[seq])]
                replay(b, label + " " + flag, q, ref[:, col], pr)


def report(rows, b, split, bank):
    y = b["y"]
    targets = np.c_[y[:, 2:4], y[:, 1], b["events"][:, 1] <= 16, b["classes"][:, 1], b["classes"][:, 3]]
    keys = ["kill", "death", "take", "early", "survive", "both"]
    loss = {}
    wins = {}
    pred = {name: np.c_[v[:, 1] + v[:, 3], v[:, 2] + v[:, 3], v[:, 4:6], v[:, 1], v[:, 3]] for name, v in bank.items()}
    for name, v in bank.items():
        preds = pred[name]
        loss[name] = np.c_[((v[:, :4] - b["classes"]) ** 2).sum(1), (preds - targets) ** 2]
        wins[name + "_direct"] = (v[:, 6:7] - y[:, 4:5]) ** 2
        wins[name + "_price"] = (v[:, 7:8] - y[:, 4:5]) ** 2
        if split != "strict":
            continue
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            keys + ["direct", "price"],
            np.c_[preds, v[:, 6:8]],
            np.c_[targets, y[:, 4], y[:, 4]],
        )
        if name in ("activity", "plain", "line", "both", "change"):
            alarms(rows, b, name, preds, targets, pred["activity"])
    ids = np.arange(len(y))
    scopes = dict(all=ids, first=e.first(b, ids))
    if split == "strict":
        scopes.update(
            open=np.flatnonzero(b["haslane"]),
            wall=np.flatnonzero(b["haswall"]),
            smoke=np.flatnonzero(b["hassmoke"]),
            any_smoke=np.flatnonzero(b["smoke"]),
            changed=np.flatnonzero(b["changed"]),
            opened=np.flatnonzero(b["opened"]),
            closed=np.flatnonzero(b["closed"]),
            multiple=np.flatnonzero(b["multi"]),
            flash=np.flatnonzero(b["flash"]),
        )
        for key, mask in (("smoke", b["hassmoke"]), ("wall", b["haswall"])):
            matches(rows, b, mask, key)
        for state, mask in (("correct", y[:, 3] == 0), ("miss", y[:, 3] == 1)):
            q = np.flatnonzero(mask & b["hassmoke"])
            one, two = pred["plain"][:, 1], pred["both"][:, 1]
            replay(b, "smoke " + state, q[np.argmax((one - two)[q])], one, two)
    for scope, idx in scopes.items():
        main = scope in ("all", "first")
        arms = [
            ("activity", "both"),
            ("plain", "both"),
            ("plain", "line"),
            ("line", "both"),
            ("rotate", "line"),
            ("lag", "line"),
            ("late", "line"),
            ("line", "change"),
        ]
        if main:
            arms += [
                ("activity", "line"),
                ("activity", "plain"),
                ("near", "both"),
                ("line", "flash"),
                ("fixed_rotate", "line"),
                ("fixed_lag", "line"),
                ("placebo", "change"),
            ]
        p.score(rows, b, split, scope, idx, arms, loss, ["joint"] + keys, "tactical")
        compare = [("activity_price", "both_price"), ("plain_price", "both_price"), ("both_direct", "both_price")]
        if main:
            compare += [
                ("line_price", "both_price"),
                ("threat_direct", "both_price"),
                ("resources_direct", "both_price"),
                ("near_price", "both_price"),
                ("activity_direct", "both_direct"),
                ("activity_direct", "both_price"),
                ("rotate_price", "line_price"),
                ("lag_price", "line_price"),
            ]
        p.score(rows, b, split, scope, idx, compare, wins, ["actor_side"], "win")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    split=split,
                    scope=scope,
                    design="observed",
                    endpoint="joint",
                    n=len(idx),
                    take=targets[idx, 2].sum(),
                    early=targets[idx, 3].sum(),
                    source=b["source"][idx].sum(),
                    kill=y[idx, 2].sum(),
                    death=y[idx, 3].sum(),
                    wins=y[idx, 4].sum(),
                )
            )


def main():
    d = development()[0]
    b = p.sample(d)
    features = dataset(b)
    # Reuse Johannsenite's paired scoring hooks for Line's fixed controls.
    features["paired"] = features.pop("line")
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        wide = split == "strict"
        selected = (
            features
            if wide
            else {
                key: features[key]
                for key in ("resources", "threat", "activity", "plain", "both", "rotate", "lag", "paired")
            }
        )
        bank = j.fit(b, selected, cv, wide)
        bank["line"] = bank.pop("paired")
        report(rows, b, split, bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "schefferitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
