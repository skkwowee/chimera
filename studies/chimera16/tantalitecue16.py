"""Tantalite. What happens when a pair loses its firing line?

At each preplant development clock 0,16,32,48,64 ticks after a Refuge
wound, include every live opposing pair with a line in either direction
a quarter second ago and neither now. Deduplicate round, tick and pair,
choosing the latest anchor. Name the larger horizontal mover over that
quarter as focal (T wins a tie). This need not be who broke the angle.
No requirement on where either looks or who is hurt. Prefix only.

Primary binary Brier for renewed contact in the next half-second. Any
sampled line between the live pair at +16 or +32, or gun HP between the
pair in ticks 1..32. Compare Full vs Raw. Raw has resources, recent gun
events, aim and change, surrounding threats and 250 ms displacement.
Full adds recent step and shot proxies, braking and opening probes.
Kinetic adds just braking and probes, Brake only braking, Sound only
sound. Stale, wrong and reverse preserve sound and the base. Replace
the most recent 125 ms stride with the previous 125 ms stride, another
live teammate's where possible, or its negative. Frozen-smoke probes
move one player or both, cap straight-line travel at head and torso
obstructions and hold stance. No floor, hull or acceleration model.

After inspecting primary results, check Trace, Width and Edge. Trace
adds a replay of the previous 250 ms in eight interpolated steps under
current smoke, moving either or both players back. Width adds current
firearm lines to shoulders 12 units from chest center. Edge adds both
blocks. Line labels use only sampled reopening. Quiet tests held rows
where neither player fired in the previous 250 ms. Sound flags a rival
step or shot in two 250 ms bins within 1100 or 2000 units, respectively,
using poses at bin end. Mask friendly ambiguity, missing events count
as absence. Raw and direct are converged logistic models. Direct uses
the Full design. Remaining feature variants take one joint Newton
step from Raw. Stale, wrong and reverse substitute only in the probe.

Also score gun HP between these two in 96 ticks, death of the focal
player by any killer in 128, then focal side winning. Never filter on
future plant, survival or round duration. Stage fits training-label
conditional probabilities then marginalizes using held predictions.
Link contact to damage and death, then death to win. Conditional fits
have one shared price coefficient. Hindsight uses a realized label.
Compact refits the conditional models on Raw to isolate whether
feeding an Edge forecast adds anything to Raw. Raw_path keeps the
same conditional fits but starts with Raw contact risk. Both are
exploratory. First calls use Direct, count median seconds of lead
on hits and the number with at least 16 ticks of lead.
Strict excludes teams, event and map. Fixed forecast intervals resample
series. Overlapping clocks. First keeps earliest clock per round,
T and CT slot order breaks ties. Spectator review only. Lines, sounds
and movement imply neither perception nor intent nor causation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from aragonitebank16 import OUT, development, history, prefix, sight, window
from aragonitefeatures16 import degrees, norm
from orpimentscore16 import assess
from rhodonitecue16 import (
    TriangleMesh,
    clear,
    clouds,
    expit,
    eye,
    forecast,
    groups,
    logistic,
    obscured,
    rotate,
    rtcore_scene,
)


def cohort():
    b = history()
    d = development()[0]
    off = np.arange(-16, 97, 16)
    loc = np.searchsorted(b["off"], off)
    np.testing.assert_array_equal(b["off"][loc], off)
    n = len(b["r"])
    x = b["x"][:, loc].reshape(-1, 10, 15)
    frame = d.iloc[np.repeat(b["r"], len(off))].reset_index(drop=True)
    frame["seconds"] = (b["tick"][:, None] - b["start"][:, None] + off).ravel() / 64
    seen = sight(dict(cur=x, frame=frame, live=x[:, :, 5] > 0)).reshape(n, len(off), 10, 10)
    print("rays", seen.sum(), flush=True)
    pair = seen[:, :, :5, 5:] | seen[:, :, 5:, :5].swapaxes(2, 3)
    ix, k, i, j = np.where(pair[:, :5] & ~pair[:, 1:6])
    j += 5
    k += 1
    age = off[k]
    raw = x.reshape(n, len(off), 10, 15)
    r = b["r"][ix]
    tick = b["tick"][ix] + age
    m = (raw[ix, k, i, 5] > 0) & (raw[ix, k, j, 5] > 0) & (age < b["remaining"][ix]) & (tick < b["plant"][ix])
    s = np.flatnonzero(m)
    s = s[np.lexsort((age[s], j[s], i[s], tick[s], r[s]))]
    key = ((r[s] * 10**7 + tick[s]) * 10 + i[s]) * 10 + j[s]
    s = s[np.r_[True, key[1:] != key[:-1]]]
    ix, k, i, j, r, tick, age = (v[s] for v in (ix, k, i, j, r, tick, age))
    offsets = age[:, None] - np.array([0, 8, 16])
    loc = np.searchsorted(b["off"], offsets)
    np.testing.assert_array_equal(b["off"][loc], offsets)
    poses = b["x"][ix[:, None], loc]
    stride = norm(poses[:, 0, :, :2] - poses[:, 2, :, :2])
    a = np.arange(len(r))
    turn = stride[a, i] < stride[a, j]
    f, g = np.where(turn, j, i), np.where(turn, i, j)
    frame = d.iloc[r].reset_index(drop=True)
    frame["seconds"] = (tick - b["start"][ix]) / 64
    with np.load(OUT / "popfire-local.npz") as data:
        e = data["events"]
    z = dict(
        r=r,
        tick=tick,
        frame=frame,
        age=age,
        x=poses,
        f=f,
        g=g,
        seen=seen[ix, k],
        past=seen[ix, k - 1],
        **prefix(e, r, tick),
    )
    # Outcomes start strictly after the reading.
    h, events = window(e, r, tick, 128)
    _, t, p, q, gun, kind, hp = events.T
    damage = (gun == 1) & (kind == 0) & (hp > 0) & (((p == f[h]) & (q == g[h])) | ((q == f[h]) & (p == g[h])))
    death = (kind == 1) & (q == f[h])

    def lag(mask):
        out = np.full(len(r), 999)
        np.minimum.at(out, h[mask], (t - tick[h])[mask])
        return out

    hurt = lag(damage)
    dead = lag(death)
    line = np.where(pair[ix, k + 1, i, j - 5], 16, np.where(pair[ix, k + 2, i, j - 5], 32, 999))
    onset = np.minimum(hurt, line)
    y = dict(
        contact=onset <= 32, line=line <= 32, damage=hurt <= 96, death=dead <= 128, win=frame.win.to_numpy() == (f < 5)
    )
    print("pairs, rounds, rates", len(r), len(np.unique(r)), {k: v.mean() for k, v in y.items()}, flush=True)
    return d, z, y, dict(contact=onset, line=line, damage=hurt, death=dead)


def probe(z, steps):
    x = z["x"][:, 0]
    frame = z["frame"]
    bank = clouds(frame)
    head = eye(x)
    chest = x[:, :, :3].copy()
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    out = {name: np.zeros((len(x), 6), float) for name in steps}
    out["trace"] = np.zeros((len(x), 6))
    out["width"] = np.zeros((len(x), 2))
    for name, idx in frame.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)

        def clip(h, c, v, scene=scene):
            speed = norm(v)
            unit = np.ascontiguousarray(v / speed.clip(0.001)[:, None], dtype="f")
            unit[speed < 0.001] = [1, 0, 0]
            wall = np.minimum(*(scene.run(np.ascontiguousarray(o, dtype="f"), unit, query="DISTANCE") for o in (h, c)))
            return unit * np.minimum(speed, (wall - 1).clip(0))[:, None]

        def opens(a, b, c, d, scene=scene, idx=idx):
            both = clear(scene, a, b)
            return ((both | clear(scene, a, d)) & ~obscured(bank, idx, a, d)) | (
                (both | clear(scene, b, c)) & ~obscured(bank, idx, b, c)
            )

        f, g = z["f"][idx], z["g"][idx]
        a, b = head[idx, f], head[idx, g]
        c, d = chest[idx, f], chest[idx, g]
        # Frozen-smoke reconstruction of the path that just shut the angle.
        # Interpolate head and torso between sampled poses, not latent velocity.
        traces = []
        for j in range(1, 9):
            u = (j - 1) // 4
            fraction = j / 4 - u
            before = z["x"][idx, u]
            after = z["x"][idx, u + 1]
            t = before + (after - before) * fraction
            q = eye(t)
            v = t[:, :, :3].copy()
            v[:, :, 2] += 45 - 14 * t[:, :, 11]
            row = np.arange(len(t))
            af, bg = q[row, f], q[row, g]
            cf, dg = v[row, f], v[row, g]
            traces.append(np.c_[opens(af, b, cf, d), opens(a, bg, c, dg), opens(af, bg, cf, dg)])
        out["trace"][idx] = np.c_[np.mean(traces[:4], 0), np.mean(traces[4:], 0)]
        # Coarse current silhouette. A shoulder can clear the wall while
        # head and chest centers are behind it. Do not move the shooting eye.
        diff = d - c
        perp = np.c_[-diff[:, 1], diff[:, 0], np.zeros(len(c), "f")]
        perp /= norm(perp).clip(1)[:, None]
        for j, (actor, target) in enumerate(((a, d), (b, c))):
            side = []
            for k in (-12, 12):
                edge = target + perp * k
                side.append(clear(scene, target, edge) & clear(scene, actor, edge) & ~obscured(bank, idx, actor, edge))
            out["width"][idx, j] = np.any(side, 0)
        for mode, (left, right) in steps.items():
            for n, scale in enumerate((1, 3)):
                v = clip(a, c, scale * left[idx])
                w = clip(b, d, scale * right[idx])
                out[mode][idx, 3 * n : 3 * n + 3] = np.c_[
                    opens(a + v, b, c + v, d), opens(a, b + w, c, d + w), opens(a + v, b + w, c + v, d + w)
                ]
        del mesh, scene, tri
    return out


def blocks(z):
    x = z["x"]
    now, mid, past = x.transpose(1, 0, 2, 3)
    a = np.arange(len(x))
    f, g = z["f"], z["g"]
    live = now[:, :, 5] > 0
    peer = rotate(live)
    cur = now[:, :, :3]
    d = cur[a, g] - cur[a, f]
    length = norm(d)
    bearing = d / length[:, None].clip(1)
    main = [np.c_[f < 5, z["age"] / 64, z["frame"].seconds / 90, np.exp(-length / 500), np.log1p(length)]]
    sound = []
    changes = []
    steps = {k: [] for k in ("fresh", "wrong", "reverse", "stale")}
    aim = degrees(now)
    then = degrees(past)
    recent = cur - mid[:, :, :3]
    previous = mid[:, :, :3] - past[:, :, :3]
    for p, q, sign in ((f, g, 1), (g, f, -1)):
        same = p[:, None] // 5 == np.arange(10) // 5
        mate = same & live
        u = now[a, p]
        before = past[a, p]
        delta = u[:, :3] - before[:, :3]
        speed = norm(delta)
        toward = sign * (delta * bearing).sum(1)
        gaze = np.exp(-aim[a, p, q] / 10)
        earlier = np.exp(-then[a, p, q] / 10)
        v = recent[a, p]
        w = previous[a, p]
        fresh = norm(v)
        prior = norm(w)
        opposed = (v * w).sum(1) / (fresh * prior).clip(1)
        stop = (fresh < 4) & (prior > 10)
        back = (opposed < -0.5) & (fresh > 3) & (prior > 3)
        acts = z["activity"][a, p]
        incoming = z["seen"][a, :, p]
        ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
        direct = np.c_[
            mate.sum(1),
            (now[:, :, 5] * mate).sum(1) / 100,
            (now[:, :, 7] * mate).sum(1) / 4500,
            u[:, 5] / 100,
            u[:, 6] / 100,
            u[:, 7] / 4500,
            u[:, 8] > 0,
            u[:, 9],
            u[:, 10],
            u[:, 11],
            u[:, 14] > 0,
            np.exp(-acts[:, 0] / 10),
            np.exp(-acts[:, 1] / 20),
            np.exp(-acts[:, 2] / 20),
            np.exp(-z["last_hit"][a, p, q] / 12),
            gaze,
            np.exp(-aim[a, p, q] / 45),
            earlier,
            z["past"][a, p, q],
            incoming.sum(1),
            z["seen"][a, p].sum(1),
            (incoming * np.exp(-aim[a, :, p] / 12) * ready).max(1),
            speed / 60,
            toward / 60,
            abs(delta[:, 2]) / 32,
            (speed < 5),
            gaze * (speed < 8),
        ]
        main.append(direct)
        changes.append(
            np.c_[
                fresh / 30,
                prior / 30,
                opposed,
                stop,
                back,
                (prior - fresh).clip(0) / 30,
                gaze * stop,
                gaze * back,
                gaze * (fresh < 5),
                np.exp(-degrees(mid)[a, p, q] / 10),
            ]
        )
        # The speaker may be any opponent, here retain only the named rival's
        # emission if no other teammate of the listener masks that bin.
        for h, pose in enumerate((now, past)):
            for c, radius in enumerate((1100, 2000)):
                emit = z["emit"][:, h, c] & (pose[:, :, 5] > 0)
                audible = emit & (norm(pose[:, :, :3] - pose[a, p, None, :3]) < radius)
                report = audible[a, q] & ~(audible & same & (np.arange(10) != p[:, None])).any(1)
                sound.append(np.c_[report, report * (gaze - earlier)])
        steps["fresh"].append(v)
        steps["wrong"].append(recent[a, peer[a, p]])
        steps["reverse"].append(-v)
        steps["stale"].append(w)
    base = np.column_stack(main)
    brake = np.column_stack(changes)
    audio = np.column_stack(sound)
    rays = probe(z, steps)
    forms = dict(
        brake=brake,
        sound=audio,
        kinetic=np.c_[brake, rays["fresh"]],
        no_probe=np.c_[brake, audio],
        full=np.c_[brake, audio, rays["fresh"]],
    )
    for k in ("wrong", "reverse", "stale"):
        forms[k] = np.c_[brake, audio, rays[k]]
    forms["trace"] = np.c_[forms["full"], rays["trace"]]
    forms["width"] = np.c_[forms["full"], rays["width"]]
    forms["edge"] = np.c_[forms["trace"], rays["width"]]
    return base, forms, rays, brake


def stages(all_x, cv, y, pred, width):
    # Fit the same direct design to convergence with and without a
    # realized input in training. Never plug held outcomes into Stage.
    edges = [("contact", "damage"), ("contact", "death"), ("death", "win")]
    for task in y:
        pred[task]["direct"] = np.empty(len(all_x))
    for _, child in edges:
        for name in ("stage", "hindsight", "compact", "raw_path"):
            pred[child][name] = np.empty(len(all_x))
    for a, b in zip(*cv, strict=True):
        train = all_x[a]
        normed = ((all_x - train.mean(0)) / train.std(0).clip(0.025)).clip(-5, 5)
        x = np.c_[np.ones(len(all_x)), normed]
        tr = x[a]
        te = x[b]
        beta = {}
        for task in y:
            beta[task] = logistic(tr, y[task][a], penalty=100)
            pred[task]["direct"][b] = expit(te @ beta[task])
        for parent, child in edges:
            weighted = np.c_[tr, 6 * y[parent][a]]
            coef = logistic(weighted, y[child][a], start=beta[child], penalty=100)
            base = te @ coef[:-1]
            lo, hi = expit(base), expit(base + 6 * coef[-1])
            p = pred[parent]["stage" if parent == "death" else "direct"][b]
            pred[child]["stage"][b] = lo + p * (hi - lo)
            pred[child]["hindsight"][b] = np.where(y[parent][b], hi, lo)
            compact = np.c_[tr[:, : width + 1], 6 * y[parent][a]]
            coef = logistic(compact, y[child][a], penalty=100)
            state = te[:, : width + 1] @ coef[:-1]
            lo, hi = expit(state), expit(state + 6 * coef[-1])
            for variant, src in (("compact", "edge"), ("raw_path", "raw")):
                p = pred[parent][src if parent == "contact" else variant][b]
                pred[child][variant][b] = lo + p * (hi - lo)


def calls(rows, z, task, p, y, lag, threshold, brake, rays):
    a = np.flatnonzero(p >= threshold)
    ix = a[np.unique(z["r"][a], return_index=True)[1]]
    success = y[ix]
    hits = ix[success]
    print(
        task,
        "calls hits forecast lead",
        len(ix),
        len(hits),
        round(p[ix].mean(), 4),
        np.median(lag[hits]) / 64,
        flush=True,
    )
    rows.append(
        dict(
            split="strict",
            scope="first_call",
            task=task,
            n=len(ix),
            model="direct",
            forecast=p[ix].mean(),
            observed=success.mean(),
            threshold=threshold,
            hits=len(hits),
            rounds=len(np.unique(z["r"])),
            lead16=(lag[hits] >= 16).sum(),
            lead_s=np.median(lag[hits]) / 64,
        )
    )
    for sel in (hits, ix[~success], hits[lag[hits] >= 16]):
        if not len(sel):
            continue
        i = sel[p[sel].argmax()]
        row = z["frame"].iloc[i]

        def slot(j):
            return ("T" if j < 5 else "CT") + str(j % 5 + 1)

        print(
            "example",
            task,
            row.series,
            row.demo,
            row["map"],
            row["round"],
            z["tick"][i],
            slot(z["f"][i]),
            slot(z["g"][i]),
            round(p[i], 3),
            lag[i],
            (z["tick"][i] + lag[i] if y[i] else "miss"),
            z["age"][i],
            np.round(brake[i, :5], 2),
            rays["fresh"][i],
            rays["trace"][i],
            rays["width"][i],
            flush=True,
        )


def main():
    d, z, y, leads = cohort()
    base, forms, rays, brake = blocks(z)
    full = np.c_[base, forms["full"]].astype(float)
    rows = []
    print("features", base.shape, full.shape, flush=True)
    for split, cv in groups(d, z):
        seen, pred = forecast(base, forms, y, cv)
        assert seen.all()
        stages(full, cv, y, pred, base.shape[1])
        for task, label in y.items():
            assert all(np.isfinite(p).all() for p in pred[task].values())
            assess(rows, z, z["frame"], split, task, label, pred[task], ["full"])
            if task in ("contact", "line", "damage"):
                assess(
                    rows,
                    z,
                    z["frame"],
                    split,
                    task,
                    label,
                    {k: pred[task][k] for k in ("edge", "raw", "kinetic", "trace")},
                    ["edge"],
                )
            if "stage" in pred[task]:
                assess(
                    rows,
                    z,
                    z["frame"],
                    split,
                    task,
                    label,
                    {k: pred[task][k] for k in ("compact", "raw", "raw_path", "stage")},
                    ["compact"],
                )
                assess(
                    rows,
                    z,
                    z["frame"],
                    split,
                    task,
                    label,
                    {k: pred[task][k] for k in ("stage", "raw", "direct", "hindsight")},
                    ["stage"],
                )
            if task in ("contact", "line", "damage"):
                a = np.arange(len(label))
                quiet = (z["activity"][a, z["f"], 0] >= 16) & (z["activity"][a, z["g"], 0] >= 16)
                bank = {k: pred[task][k][quiet] for k in ("full", "raw", "kinetic", "stale", "edge")}
                assess(
                    rows,
                    dict(r=z["r"][quiet]),
                    z["frame"].iloc[quiet],
                    split,
                    task + "_quiet",
                    label[quiet],
                    bank,
                    ["full"],
                )
            print(
                split, task, {k: round(float(((p - label) ** 2).mean()), 6) for k, p in pred[task].items()}, flush=True
            )
            if split == "strict" and task != "win":
                calls(
                    rows,
                    z,
                    task,
                    pred[task]["direct"],
                    label,
                    leads[task],
                    0.55 if task != "death" else 0.45,
                    brake,
                    rays,
                )
    pd.DataFrame(rows).to_csv(OUT / "tantalitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
