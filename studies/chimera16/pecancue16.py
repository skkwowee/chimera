"""Pecan. Hidden attackers at a regular preplant clock, development only.

Primary fixed before scoring. Take every living recipient with no open
four-point body ray to or from any opponent, and at least two living
opponents within 800 units. Predict which nearby opponent first deals
opposing gun damage to that player, only if it arrives at ticks +64..192.
All early, tied, distant and missing hits use the null state. Strict
equal-recipient six-class Brier for joint trajectories versus directional
velocity, lateral exposure, current aim, fire, step and match controls.

At each pause a player has seven possible paths: stay put, or move
straight in one of six headings spaced 60 degrees apart. First heading
is displacement over the preceding 16 ticks, falling back to yaw at
speeds ≤25. Translation uses the observed speed clipped to 100..220
game units per second. Stop each path when an eye or upper-body segment
is blocked or the level floor probe misses. Coordinates remain at their
starting elevation. Stance, aim, smoke and turn rate are held fixed with
no additional rotation. At 0.5/1/1.5/2 s, test from the candidate eye to
head and upper torso. Mask openings through a current modeled smoke
using its torso segment. Clearance is a static proxy, not a game physics
simulation or evidence of perception, action or intention.

Write v for speed divided by 220 and capped at one. Fixed still weight
.55-.45v. Moving weights proportional to exp((.25+2.5v) cos(turn)).
Assume independent paths and pool over both players. Features include
probability of an opening at any sample, opening with either stationary,
opening by time, and peak alignment-weighted exposure in each direction.
Back reverses only the movement weights. Flat keeps still probability
but weights all moves equally. Solo averages one moving player at a time.
Wrong rotates all added signals among this recipient's nearby opponents.
The Flat versus Base
comparison and Flat transfer estimates follow the
initial strict results and are exploratory. The shared base includes directional pair features from Edgeboard, fixed
aim, speed and closing terms and any opening from Triggerpath through
one second. All fits use candidate-set multinomial logits with fixed
null score, fold-standardized features clipped at six and ridge 100.
The fixed kernel is a research proxy, not fitted behavior probabilities.

Inc is the primary incoming target. Out switches to first outgoing hit.
Clean requires Inc before any personal outgoing hit. Later also requires
the Inc opponent to kill this recipient within 320 ticks, by any means.
Any includes early first incoming hits. All observed events are within
round. Tied candidates or first attackers outside range use null, even
if a nearby candidate deals damage later. Score all selected actors, even
where several share a pause or round. Strict excludes tested teams, map
and event. Maps, teams and extra are separate overlapping refits.

Choice is top-candidate accuracy conditional on actual non-null events.
Marginal Brier and ten-bin calibration concern event occurrence. Positive
gain lowers summed Brier or raises accuracy. Whole-series intervals hold
forecasts fixed. First picks the highest named probability at the first
qualifying clock per round. Same uses the first player and clock that
qualify under either Base or Fan. Volume100 retrospectively sets each
model's threshold by the 100th highest round peak. Lead among correct
calls starts at the pause. Too early counts an otherwise matching earlier
incoming attacker. Fatal counts Later. All predictions and future labels
in the local anonymous archive are for spectator review only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import OUT, development
from nyssacue16 import law
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

CACHE = OUT / "pecancue-rays-local.npz"
CLOCKS = np.array([0.5, 1, 1.5, 2])


def roster():
    d, h = development()[:2]
    with np.load(OUT / "edgeboard-local.npz") as f:
        r = f["r"]
        m = f["state"].reshape(len(r), 10, 5, 27)
        hidden = ~m[..., 13:15].any((2, 3))
        near = m[..., 0] >= np.exp(-800 / 900)
    k, i = np.where(hidden & (near.sum(2) >= 2))
    q = r[k]
    valid = near[k, i]
    enemy = np.arange(5) + 5 * (1 - i[:, None] // 5)
    u, w = np.where(valid)
    a = i[u]
    b = enemy[u, w]
    x = h[q, -1]
    assert (x[np.arange(len(i)), i, 5] > 0).all() and not x[..., 13].any()
    assert (x[u, b, 5] > 0).all()
    assert (np.linalg.norm(x[u, a, :3] - x[u, b, :3], axis=1) <= 800.01).all()
    print("locations", len(k), len(u), flush=True)
    return dict(
        k=k,
        r=q,
        i=i,
        enemy=enemy,
        u=u,
        w=w,
        a=a,
        b=b,
        frame=d.iloc[q].reset_index(drop=True),
        allrows=r,
        valid=valid,
        x=x,
    )


def start(c):
    x = c["x"]
    pre = np.load(OUT / "finepose-local.npy", mmap_mode="r")[c["r"], -3]
    dx = x[..., :2] - pre[..., :2]
    dx[pre[..., 5] <= 0] = 0
    speed = (4 * np.linalg.norm(dx, axis=2)).clip(0, 250)
    yaw = np.deg2rad(x[..., 3])
    heading = np.where(speed > 25, np.arctan2(dx[..., 1], dx[..., 0]), yaw)
    c.update(speed=speed, heading=heading)
    return heading, speed


def motion(scene, x, yaw, speed):
    # Six directions 60 degrees apart and standing still.
    angles = yaw[:, None] + np.arange(6, dtype="f") * np.pi / 3
    ux, uy = np.cos(angles), np.sin(angles)
    velocity = np.stack((ux, uy, np.zeros_like(ux)), 2)
    step = velocity * (0.25 * speed.clip(100, 220))[:, None, None]
    mid = x[:, :3].copy()
    mid[:, 2] += 45 - 14 * x[:, 11]
    eye = x[:, :3].copy()
    eye[:, 2] += 64 - 18 * x[:, 11]
    displacement = np.zeros_like(step)
    free = np.ones(angles.shape, bool)
    out = []
    for turn in range(8):
        who, slot = np.where(free)
        if len(who):
            arc = displacement[who, slot]
            transition = step[who, slot]
            root = mid[who] + arc
            ok = clear(scene, root, root + transition)
            root = eye[who] + arc
            ok &= clear(scene, root, root + transition)
            root = x[who, :3] + arc + transition
            ok &= ~clear(scene, root + np.array([0, 0, 18], "f"), root - np.array([0, 0, 42], "f"))
            free[who, slot] = ok
        displacement[free] += step[free]
        if turn % 2:
            out.append(np.concatenate((np.zeros((len(x), 1, 3), "f"), displacement), 1))
    return eye, mid, np.stack(out, 1)


def extract(c):
    if CACHE.exists():
        return
    x = c["x"]
    u = c["u"]
    a, b = c["a"], c["b"]
    bank = clouds(c["frame"])
    keys = np.c_[c["r"][u], a, b]
    score = np.zeros((len(u), 4, 7, 7, 3), "f")
    speed = c["speed"]
    heading = c["heading"]
    for arena, ix in c["frame"].iloc[u].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for k in range(0, len(ix), 1200):
            j = ix[k : k + 1200]
            row = u[j]
            actor, foe = a[j], b[j]
            e, m, move = motion(scene, x[row, actor], heading[row, actor], speed[row, actor])
            f, _, sweep = motion(scene, x[row, foe], heading[row, foe], speed[row, foe])
            orientation = x[row, foe]
            yaw, pitch = np.deg2rad(orientation[:, 3:5]).T
            forward = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            aim = x[row, actor]
            yaw, pitch = np.deg2rad(aim[:, 3:5]).T
            back = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            # Reuse zero or arrested displacements along clipped paths.
            for t in range(4):

                def choices(v, t=t):
                    pts = v[:, t]
                    mask = (pts**2).sum(2) > 0
                    mask[:, 0] = True
                    return mask, np.where(mask, np.arange(7), 0)

                left, v = choices(move)
                right, w = choices(sweep)
                b0, l, r = np.where(left[:, :, None] & right[:, None, :])
                origin = f[b0] + sweep[b0, t, r]
                body = m[b0] + move[b0, t, l]
                head = e[b0] + move[b0, t, l]
                seen = clear(scene, origin, body) | clear(scene, origin, head)
                valid = np.flatnonzero(seen)
                seen[valid] &= ~obscured(bank, row[b0[valid]], origin[valid], body[valid])

                def aligned(beam, line):
                    dot = (beam * line).sum(1) / np.linalg.norm(line, axis=1).clip(min=1)
                    return np.exp(-np.degrees(np.arccos(dot.clip(-1, 1))) / 14)

                hit = aligned(forward[b0], body - origin)
                ans = aligned(back[b0], origin - head)
                sample = np.zeros((len(j), 7, 7, 3), "f")
                sample[b0, l, r] = np.c_[seen, hit * seen, ans * seen]
                score[j, t] = sample[np.arange(len(j))[:, None, None], v[:, :, None], w[:, None, :]]
        print(arena, len(ix), flush=True)
        del mesh, scene, tri
    assert not score[:, :, 0, 0].any()
    np.savez_compressed(CACHE, keys=keys, x=score)


def targets(c):
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(f["r"], c["allrows"])
        t = f["time"]
    i = c["i"]
    enemy = c["enemy"]
    incoming = t[c["k"][:, None], enemy * 5 + i[:, None] % 5]
    outgoing = t[c["k"][:, None], i[:, None] * 5 + enemy % 5]
    row = np.arange(len(i))
    valid = c["valid"]
    with np.load(OUT / "outcomes-local.npz") as f:
        when = f["when"][c["r"], i]
        killer = f["who"][c["r"], i]

    def pick(times, minimum=64):
        first = times.min(1)
        known = (times == first[:, None]).sum(1) == 1
        slot = times.argmin(1)
        eligible = (first >= minimum) & (first <= 192) & known & valid[row, slot]
        return np.where(eligible, slot, 5)

    inc = pick(incoming)
    out = pick(outgoing)
    clean = np.where(incoming.min(1) < outgoing.min(1), inc, 5)
    later = np.where((when >= 64) & (killer == enemy[row, inc.clip(0, 4)]), inc, 5)
    c.update(incoming=incoming, outgoing=outgoing, lead=incoming.min(1), death=when, killer=killer)
    return dict(inc=inc, out=out, clean=clean, later=later, any=pick(incoming, 1))


def features(c):
    u, w, a, b = (c[k] for k in ("u", "w", "a", "b"))
    n = len(u)
    k = c["k"][u]
    combo = b * 5 + a % 5
    with np.load(OUT / "edgeboard-local.npz") as f:
        state = f["state"][k, combo]
        cue = f["cue"][k, combo]
        lateral = f["side"][k, combo]
        forward = f["forward"][k, combo]
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(f["r"], c["allrows"])
        link = np.minimum(a, b) * 5 + np.maximum(a, b) - 5
        trigger = f["x"][k, link]
    x = c["x"]
    speed = c["speed"]
    angle = c["heading"]
    delta = x[u, b, :3] - x[u, a, :3]
    distance = np.linalg.norm(delta, axis=1)
    heading = np.arctan2(delta[:, 1], delta[:, 0])
    moving = np.c_[
        speed[u, b],
        speed[u, a],
        -np.cos(angle[u, b] - heading) * speed[u, b],
        np.cos(angle[u, a] - heading) * speed[u, a],
    ]
    live = x[:, :, 5] > 0
    mine = np.arange(10) // 5 == a[:, None] // 5
    context = np.c_[a < 5, (live[u] & mine).sum(1), (live[u] & ~mine).sum(1), c["frame"].seconds.to_numpy()[u]]
    base = np.c_[
        context,
        distance,
        abs(delta[:, 2]),
        state[:, [0, 2, 3, 4, 7, 8, 15, 16, 17, 18, 19, 20, 21, 24, 25]],
        cue[:, [0, 1, 4, 5, 8, 9]],
        moving,
        lateral[:, :4],
        forward[:, [0, 1, 5, 6]],
        trigger[:, [2, 3, 4, 5]],
    ]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["keys"], np.c_[c["r"][u], a, b])
        q = f["x"]

    def weights(v, sign):
        amount = (v / 220).clip(0, 1)[:, None]
        stay = 0.55 - 0.45 * amount
        center = np.cos(np.arange(6) * np.pi / 3)[None]
        raw = np.exp(sign * (0.25 + amount * 2.5) * center)
        return np.c_[stay, (1 - stay) * raw / raw.sum(1, keepdims=True)].astype("f")

    def features_of(sign, solo=False):
        wa = weights(speed[u, a], sign)
        wb = weights(speed[u, b], sign)
        weight = wa[:, :, None] * wb[:, None, :]
        if solo:
            weight = weight * 0
            weight[:, :, 0] = 0.5 * wa
            weight[:, 0, :] += 0.5 * wb
        weighted = (q * weight[:, None, :, :, None]).sum((2, 3))
        chance = q[..., 0].max(1)
        any_open = (chance * weight).sum((1, 2))
        attacker = (chance[:, 0, :] * wb).sum(1)
        victim = (chance[:, :, 0] * wa).sum(1)
        fast = weighted[:, 0, 0]
        late = weighted[:, 2:, 0].mean(1)
        held = weighted[..., 1].max(1)
        returns = weighted[..., 2].max(1)
        return np.c_[any_open, attacker, victim, fast, weighted[:, 1, 0], late, held, returns]

    vote = features_of(1)
    peer = np.arange(n)
    for count in range(2, 6):
        m = np.where(c["valid"].sum(1)[u] == count)[0].reshape(-1, count)
        peer[m] = np.roll(m, 1, axis=1)
    assert (peer != np.arange(n)).all()
    c.update(fan=vote, basic=trigger, fire=cue[:, :2].any(1), signal=cue[:, 8:10].any(1), range=distance)
    return dict(
        base=base,
        fan=np.c_[base, vote],
        back=np.c_[base, features_of(-1)],
        flat=np.c_[base, features_of(0)],
        wrong=np.c_[base, vote[peer]],
        solo=np.c_[base, features_of(1, True)],
    )


def read():
    c = roster()
    start(c)
    extract(c)
    y = targets(c)
    x = features(c)
    print("events", {k: int((v < 5).sum()) for k, v in y.items()}, flush=True)
    return c, x, y


def fit(c, features, targets, split):
    with np.load(OUT / "islegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], c["allrows"])
        tr = f[split + "_train"][:, c["k"]]
        te = f[split + "_test"][:, c["k"]]
    pred = {}
    u, w = c["u"], c["w"]
    for key, mat in features.items():
        if split != "strict" and key not in ("base", "fan", "flat"):
            continue
        raw = mat.astype(float)
        tasks = ("inc",) if key not in ("base", "fan") or split != "strict" else tuple(targets)
        out = {t: np.zeros((len(c["i"]), 6)) for t in tasks}
        for train, test in zip(tr, te, strict=True):
            assert not (train & test).any()
            if not test.any():
                continue
            mask = train[u]
            held = test[u]
            x = raw[mask]
            group = u[mask]
            center = x.mean(0)
            scale = x.std(0)
            scale = np.where(scale < 1e-7, 1, scale)
            tr_x = np.c_[np.ones(len(x)), ((x - center) / scale).clip(-6, 6)]
            te_x = np.c_[np.ones(held.sum()), ((raw[held] - center) / scale).clip(-6, 6)]
            for task, p in out.items():
                true = (targets[task][group] == w[mask]).astype(float)
                coef = law(tr_x, group, true, 100)
                p[test, 5] = 1.0
                p[u[held], w[held]] = np.exp((te_x @ coef).clip(-50, 50))
                p[test] /= p[test].sum(1, keepdims=True)
        for task, q in out.items():
            assert np.isfinite(q).all() and np.allclose(q.sum(1), te.any(0))
            assert (q[:, :5][~c["valid"]] == 0).all()
            pred.setdefault(task, {})[key] = q
        used = te.any(0)
        loss = ((out["inc"][used] - np.eye(6)[targets["inc"][used]]) ** 2).sum(1)
        print(split, key, len(loss), loss.mean(), flush=True)
    return pred, te.any(0)


def compare(c, y, pred, split, test, rows):
    frame = c["frame"]
    i = c["i"]
    first = ~frame.assign(slot=i).duplicated(["series", "demo", "round", "slot"]).to_numpy()
    exposure = np.zeros((len(i), 5))
    exposure[c["u"], c["w"]] = c["fan"][:, 0]
    current = np.zeros_like(exposure, bool)
    current[c["u"], c["w"]] = c["basic"][:, 2] > 0
    noise = np.zeros_like(exposure, bool)
    noise[c["u"], c["w"]] = c["fire"]
    scopes = dict(all=test)
    if split == "strict":
        scopes.update(
            first=first,
            three=c["valid"].sum(1) > 2,
            quiet=~noise.any(1),
            blank=~current.any(1),
            open=current.any(1),
            moving=c["speed"][np.arange(len(i)), i] > 120,
            resting=c["speed"][np.arange(len(i)), i] < 30,
            exclude_dust=frame["map"].to_numpy() != "dust2",
        )
    for name, bank in pred.items():
        for scope, m in scopes.items():
            if scope != "all" and name != "inc":
                continue
            d = frame.iloc[m]
            label = y[name][m]
            target = np.eye(6)[label]
            active = label < 5
            tests = [(k, "fan") for k in bank if k != "fan" and (scope == "all" or k == "base")]
            if name == "inc" and scope == "all":
                tests.append(("base", "flat"))
            for ref, model in tests:
                base = bank[ref][m]
                fan = bank[model][m]

                def calc(score, t=target, yes=active):
                    b = ((score - t) ** 2).sum(1)
                    v = 1 - score[:, 5]
                    p = (score * t).sum(1)
                    mono = (v - yes) ** 2
                    z = np.argmax(score[:, :5], 1)
                    correct = z == t.argmax(1)
                    cal = abs(np.bincount((10 * v).astype(int).clip(0, 9), v - yes)).sum() / len(v)
                    return dict(
                        b=b,
                        mono=mono,
                        rank=correct.astype(float),
                        nll=-np.log(p.clip(1e-10)).mean(),
                        selection=-np.log((p[yes] / v[yes].clip(1e-10)).clip(1e-10)).mean(),
                        ece=cal,
                    )

                old = calc(base)
                new = calc(fan)
                delta = old["b"] - new["b"]
                rows.append(
                    dict(
                        task=name,
                        split=split,
                        scope=scope,
                        ref=ref,
                        model=model,
                        n=m.sum(),
                        series=d.series.nunique(),
                        rounds=d.drop_duplicates(["series", "demo", "round"]).shape[0],
                        events=active.sum(),
                        rate=active.mean(),
                        forecast=1 - fan[:, 5].mean(),
                        base=old["b"].mean(),
                        score=new["b"].mean(),
                        gain=delta.mean(),
                        ref_nll=old["nll"],
                        nll=new["nll"],
                        ref_ece=old["ece"],
                        ece=new["ece"],
                        ref_marginal=old["mono"].mean(),
                        marginal=new["mono"].mean(),
                        ref_acc=old["rank"][active].mean(),
                        accuracy=new["rank"][active].mean(),
                        ref_conditional=old["selection"],
                        conditional=new["selection"],
                        **stats(d, delta),
                    )
                )
                if scope == "all" and name == "inc":
                    print(
                        split,
                        ref,
                        model,
                        np.round([delta.mean(), rows[-1]["series_low"], rows[-1]["series_high"]], 6),
                        flush=True,
                    )
                    rows.append(
                        dict(
                            task="choice",
                            split=split,
                            scope=scope,
                            ref=ref,
                            model=model,
                            n=active.sum(),
                            base=old["rank"][active].mean(),
                            score=new["rank"][active].mean(),
                            gain=(new["rank"] - old["rank"])[active].mean(),
                            **stats(d.iloc[active], (new["rank"] - old["rank"])[active]),
                        )
                    )


def alerts(c, y, pred, rows):
    d = c["frame"]
    rounds = d.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    slot = c["i"]
    top = {k: p[:, :5].max(1) for k, p in pred["inc"].items()}

    def index(score, threshold):
        j = np.where(score >= threshold)[0]
        order = j[np.lexsort((slot[j], -score[j], sec[j], rounds[j]))]
        return order[np.unique(rounds[order], return_index=True)[1]]

    def assess(name, ids, scope, level):
        if len(ids) == 0:
            return
        candidate = pred["inc"][name][ids, :5].argmax(1)
        true = candidate == y["inc"][ids]
        correct_early = (candidate == y["any"][ids]) & ~true
        gap = c["lead"][ids][true]
        deadly = candidate == y["later"][ids]
        clean = candidate == y["clean"][ids]
        rows.append(
            dict(
                task="call",
                split="strict",
                scope=scope,
                model=name,
                threshold=level,
                n=len(ids),
                events=true.sum(),
                rate=true.mean(),
                forecast=top[name][ids].mean(),
                too_early=correct_early.sum(),
                other=((y["inc"][ids] < 5) & ~true).sum(),
                no_incoming=(c["lead"][ids] == 193).sum(),
                fatal=deadly.sum(),
                clean=clean.sum(),
                median_lead=np.median(gap) / 64 if len(gap) else np.nan,
                two_seconds=(gap >= 128).sum(),
            )
        )

    for level in (0.15, 0.25, 0.4):
        shared = index(np.maximum(top["fan"], top["base"]), level)
        for name in top:
            assess(name, index(top[name], level), "first", level)
            if name in ("base", "fan"):
                assess(name, shared, "same", level)
    for name, v in top.items():
        # A retrospective volume check, never used for a new real-time alert.
        peaks = np.zeros(rounds.max() + 1)
        np.maximum.at(peaks, rounds, v)
        level = np.sort(peaks)[-100]
        assess(name, index(v, level), "volume100", level)


def main():
    c, x, y = read()
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        pred, test = fit(c, x, y, split)
        compare(c, y, pred, split, test, rows)
        if split == "strict":
            alerts(c, y, pred, rows)
            save = {
                k: c[k]
                for k in (
                    "r",
                    "i",
                    "enemy",
                    "valid",
                    "incoming",
                    "outgoing",
                    "death",
                    "killer",
                    "lead",
                    "u",
                    "w",
                    "fan",
                    "range",
                )
            }
            save.update({task + "_" + name: p for task, models in pred.items() for name, p in models.items()})
            np.savez(OUT / "pecancue-local.npz", **save)
    pd.DataFrame(rows).to_csv(OUT / "pecancue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
