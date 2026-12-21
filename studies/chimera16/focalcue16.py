"""Which side first damages the other after a newly sampled opening?

Development only. Four half-second samples ending at each regular pause.
Find opposing pairs with any wall-clear and unsmoked line in either
direction after none at the previous sample. Do not require FOV. Omit
pairs who dealt firearm damage to each other in the preceding 32 ticks.
Hit means the first pair-specific firearm damage in ticks 1..128 after
the open sample. A simultaneous hit goes to the no-direction category.

Selecting historical samples at existing pauses favors rounds continuing
to a pause. Anchor-only sensitivity avoids this. A new sampled line need
not be the first actual line. Emission proxies do not establish hearing.
Fix the candidate identity and assess direction conditional on this
opening, including when features come from the previous blocked sample.
This is not a test of predicting the opening itself. Repeated openings
can share outcomes. First takes one eligible opening per round, before
knowing whether it yields a directional label, with slot-order ties.

Frozen, prepared, pre_* and competing* direction models use inputs
through the previous sample only. Prepared adds motion and rotation
to frozen gear, readiness, health and aim. Pre_cue uses enemy gunfire
and latest enemy step within reported radius in that half-second,
including aim and turn interactions. Other models observe the opening.
Current state includes own aim, gear and potential sight. State_fire
adds discharge count and flag. Competing (prior) and rival (current)
add flags for giving and receiving gun damage involving other enemies
within that half-second, and sight toward or from any other enemy
at that sample. The latter uses map rays, FOV, smoke and flash proxies.
A wrong player is a cyclic live teammate at the respective observation
time, with lone survivors unchanged. Counterfactual opening rays
freeze either actor, with no simulation of routes or intent.

Directional scores use unique first-hit pairs only. Joint scores over
all openings share the same opening-time hazard model throughout,
including comparisons of frozen direction forecasts. Each split omits
both test teams, tournament and map. Positive gain means lower Brier.
Series intervals condition on fixed forecasts and are pointwise across
many development comparisons. Directional percentages for a participant
with competing evidence or a discharge describe a selected population.
The analysis excludes already-resolved duels by construction.
"""

import numpy as np
import pandas as pd
from crestclock16 import step_bin
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from rotateroute16 import bootstrap


def events(d, r, k, i, j):
    starts = np.empty(len(d), int)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        starts[ix] = bounds[d["round"].to_numpy(int)[ix] - 1, 0]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    row = pd.Series(np.arange(len(d))).groupby(seq).transform("min").to_numpy()[r]
    tick = starts[r] + 64 * d.seconds.to_numpy(int)[r] - 32 * (8 - k)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    unit = 10_000_000
    assert raw[:, 1].max() < unit - 999

    def times(a, b=None):
        z = raw[(raw[:, 4] == 1) & (raw[:, 5] == (0 if b is not None else 2)) & (raw[:, 2] >= 0)]
        if b is not None:
            z = z[(z[:, 3] >= 0) & (z[:, 6] > 0)]
        key = z[:, 0] * 10 + z[:, 2]
        tag = row * 10 + a
        if b is not None:
            key = 10 * key + z[:, 3]
            tag = 10 * tag + b
        array = np.sort(np.r_[-unit, (key + 1) * unit + z[:, 1], 10**16])
        query = (tag + 1) * unit + tick
        idx = np.searchsorted(array, query, side="right")
        return np.minimum(999, array[idx] - query), np.minimum(999, query - array[idx - 1])

    a, p = times(i, j)
    b, q = times(j, i)
    ti, fi = times(i)
    tj, fj = times(j)
    shots = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    hist = np.sort(np.r_[(shots[:, 0] * 10 + shots[:, 2] + 1) * unit + shots[:, 1], 10**16])

    def guns(who, lo):
        query = (row * 10 + who + 1) * unit + tick - lo
        return np.searchsorted(hist, query, side="right") - np.searchsorted(hist, query - 32, side="right")

    hurt = raw[
        (raw[:, 4] == 1)
        & (raw[:, 5] == 0)
        & (raw[:, 6] > 0)
        & (raw[:, 2] >= 0)
        & (raw[:, 3] >= 0)
        & (raw[:, 2] // 5 != raw[:, 3] // 5)
    ]

    def contacts(a, b, lo=32):
        def count(key, tag):
            hist0 = np.sort(np.r_[(key + 1) * unit + hurt[:, 1], 10**16])
            query = (tag + 1) * unit + tick - lo
            return np.searchsorted(hist0, query, side="right") - np.searchsorted(hist0, query - 32, side="right")

        def between(x, y):
            return count(100 * hurt[:, 0] + 10 * hurt[:, 2] + hurt[:, 3], 100 * row + 10 * x + y)

        out = count(10 * hurt[:, 0] + hurt[:, 2], 10 * row + a) - between(a, b)
        incoming = count(10 * hurt[:, 0] + hurt[:, 3], 10 * row + a) - between(b, a)
        assert min(out.min(), incoming.min()) >= 0
        return np.c_[out > 0, incoming > 0].astype(float)

    return dict(
        contacts=contacts,
        r=r,
        k=k,
        i=i,
        j=j,
        prior=np.minimum(p, q),
        lag=np.minimum(a, b),
        side=(a < b),
        tie=(a == b) & (a <= 128),
        fired=np.minimum(fi, fj),
        shot=np.minimum(ti, tj),
        guns=guns,
        time=tick,
        row=row,
    )


def setup(d, h):
    live = h[:, -9:, :, 5] > 0
    eligible = live[:, :, :5, None] & live[:, :, None, 5:]
    view = dict(np.load(OUT / "pastview-local.npz"))
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")
    wall = rays.any(-1)
    line = wall & ~view["smoke"]
    clear = (line[:, :, :5, 5:] | line.transpose(0, 1, 3, 2)[:, :, :5, 5:]) & eligible
    r, k, i, j = np.where(clear[:, 5:] & ~clear[:, 4:-1])
    k += 5
    j += 5
    assert (h[r, k - 9, i, 5] > 0).all() and (h[r, k - 9, j, 5] > 0).all()
    t = events(d, r, k, i, j)
    t["wall"] = ~(wall[r, k - 1, i, j] | wall[r, k - 1, j, i])
    t["both"] = view["possible"][r, k, i, j] & view["possible"][r, k, j, i]
    t["reopen"] = clear[r, k - 2, i, j - 5]
    return t, view, rays


def lines(d, t, h, rays):
    """Which participant alone would have revealed a static line?"""
    from pathlib import Path

    from sight16 import TriangleMesh, clear, rtcore_scene

    r, k, i, j = [t[key] for key in ("r", "k", "i", "j")]
    data = np.zeros((len(r), 4, 2, 4), bool)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for mode, (l, m) in enumerate([(0, 0), (0, -1), (-1, 0), (-1, -1)]):
            a = h[r[ix], k[ix] + l, i[ix]]
            b = h[r[ix], k[ix] + m, j[ix]]
            for idx, (x, y) in enumerate([(a, b), (b, a)]):
                eye = x[:, :3].copy()
                eye[:, 2] += 64 - 18 * x[:, 11]
                torso = y[:, :3].copy()
                torso[:, 2] += 45 - 14 * y[:, 11]
                head = y[:, :3].copy()
                head[:, 2] += 64 - 18 * y[:, 11]
                delta = torso - eye
                shift = np.column_stack([-delta[:, 1], delta[:, 0], np.zeros(len(ix), dtype="f")])
                shift *= 12 / np.linalg.norm(shift, axis=1, keepdims=True).clip(min=1)
                data[ix, mode, idx] = np.column_stack(
                    [clear(scene, eye, p) for p in (torso, head, torso + shift, torso - shift)]
                )
        del mesh, scene, tri
    for key, clock in [(0, k), (3, k - 1)]:
        for side, (x, y) in enumerate([(i, j), (j, i)]):
            assert np.mean(data[:, key, side] != rays[r, clock, x, y]) < 0.0005
    return data


def norm(x):
    return np.linalg.norm(x, axis=-1)


def facing(x):
    yaw, pitch = np.deg2rad(x[:, 3:5]).T
    return np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]


def aim(x, y, gaze=None):
    eye = x[:, :3].copy()
    eye[:, 2] += 64 - 18 * x[:, 11]
    torso = y[:, :3].copy()
    torso[:, 2] += 45 - 14 * y[:, 11]
    v = torso - eye
    aligned = (facing(x if gaze is None else gaze) * v).sum(1) / norm(v).clip(min=1)
    deg = np.rad2deg(np.arccos(aligned.clip(-1, 1)))
    return np.exp(-deg / 20), np.exp(-deg / 4)


def features(d, h, t, view, rays):
    r, k, i, j = [t[key] for key in ("r", "k", "i", "j")]
    h = h[:, -9:]
    equipment = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    sound = np.load(OUT / "demosound-local.npz")
    messages = sound["events"][:, :, :, 1]
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    grid = lines(d, t, h, rays)
    gate = grid[:, 1:3].any((2, 3))
    t["opener"] = t["wall"] & (gate.sum(1) == 1)
    t["t_opens"] = gate[:, 0]
    t["sound"] = sound["available"][r]
    alt = rotate(h[r, k, :, 5] > 0)
    earlier_alt = rotate(h[r, k - 1, :, 5] > 0)
    ix = np.arange(len(r))
    t["swap"] = (alt[ix, i] != i) & (alt[ix, j] != j)

    def side(a, b, which):
        x = h[r, k, a]
        y = h[r, k, b]
        old = h[r, k - 1, a]
        other = h[r, k - 1, b]
        start = h[r, k - 2, a]
        hidden = h[r, k - 2, b]
        peer = alt[ix, b]
        near = np.exp(-norm(x[:, :3] - y[:, :3]) / 700)
        sight = view["possible"][r, k, a, b]
        angle, tight = aim(x, y)
        prior, lock = aim(old, other)
        prev, _ = aim(start, hidden)

        def kit(at):
            gun, clip, reload = equipment[r, at - 4, a].T
            actor = h[r, at, a]
            ready = (gun >= 4) & (clip > 0) & (reload == 0)
            return np.c_[
                ready,
                gun == 4,
                gun < 4,
                reload > 0,
                clip <= 2,
                actor[:, 5] / 100,
                actor[:, 7] / 5000,
                actor[:, 6] / 100,
                view["flash"][r, at, a] > 0,
                actor[:, 11],
            ], ready

        current, ready = kit(k)
        stale, was = kit(k - 1)
        frozen = np.c_[stale, prior, lock, prior * was, prev]
        state = np.c_[
            current,
            angle,
            tight,
            sight,
            sight * angle,
            sight * ready,
            ready * angle,
            angle * near,
            grid[:, 0, which].mean(1),
        ]
        base = np.c_[state, prior, lock, prior * was, prev]

        def travel(first, last, target):
            v = last[:, :3] - first[:, :3]
            bearing = target[:, :3] - last[:, :3]
            direction = bearing / norm(bearing)[:, None].clip(min=1)
            toward = (v * direction).sum(1) / 125
            sideways = norm(v - direction * toward[:, None] * 125) / 125
            return np.c_[norm(v) / 125, toward, sideways, norm(v) < 10]

        recent = travel(old, x, y)
        past = travel(start, old, other)
        initial, _ = aim(old, other, start)
        held, _ = aim(x, y, old)
        yaw = prior - initial
        rotation = angle - held
        entry = np.c_[
            gate[:, which] * t["wall"],
            grid[:, which + 1, which].mean(1) * t["wall"],
            grid[:, which + 1, 1 - which].mean(1) * t["wall"],
        ]
        move = np.c_[
            recent, past, recent[:, 0] - past[:, 0], angle * recent[:, 0], angle * recent[:, 2], recent[:, 3] * ready
        ]
        turn = np.c_[
            yaw, rotation, initial, held, abs(rotation), abs(yaw), prior * angle, yaw * angle, rotation * ready
        ]
        # Exact same aim onto the opening coordinates using frozen
        # earlier gaze isolates turning from changing target geometry.
        offset = (k - 4) * 4
        fine = poses[r, offset - 1, a]
        short, _ = aim(x, y, fine)
        last = norm(x[:, :3] - fine[:, :3]) / 31.25
        recoil = t["guns"](a, 0)
        fresh = np.c_[
            short,
            short * angle,
            last,
            angle * last,
            abs(angle - short),
            last < 0.12,
            recoil > 0,
            recoil.clip(max=5) / 5,
        ]

        # Same short interval measured 0.25s earlier, with geometry
        # held fixed at the opening. Gun counts stay unchanged.
        old_heading = poses[r, offset - 3, a]
        earlier, _ = aim(x, y, old_heading)
        pace = norm(poses[r, offset - 2, a, :3] - old_heading[:, :3]) / 31.25
        shift = np.c_[
            earlier,
            earlier * angle,
            pace,
            angle * pace,
            abs(angle - earlier),
            pace < 0.12,
            recoil > 0,
            recoil.clip(max=5) / 5,
        ]

        def soundcue(emitter, age):
            # Latest step in the interval ending at the previous blocked
            # sample, evaluated at last preceding half-second listener pose.
            msg = messages[r, step_bin(k - age), emitter]
            loc = h[r, k - age - 1, a, :3]
            heard = (msg[:, 0] > 0) & (norm(loc - msg[:, 3:6]) <= msg[:, 2])
            firing = t["guns"](emitter, 32 * age) > 0
            return np.c_[
                heard,
                firing,
                heard * prior,
                firing * prior,
                heard * yaw,
                firing * yaw,
                heard * rotation,
                firing * rotation,
            ]

        cues = soundcue(b, 1)
        wrong = soundcue(peer, 1)
        lag = soundcue(b, 2)
        prepared = np.c_[frozen, past, yaw, abs(yaw)]
        other_source = soundcue(earlier_alt[ix, b], 1)
        step_any = messages[r, step_bin(k - 1), b, 0] > 0
        reach_free = np.c_[step_any, cues[:, 1], step_any * prior, cues[:, 3], step_any * yaw, cues[:, 5]]
        exposed = messages[r, step_bin(k - 1), b]
        age = exposed[:, 1] / 32
        listener = (1 - age[:, None]) * old[:, :3] + age[:, None] * start[:, :3]
        interpolated = step_any & (norm(listener - exposed[:, 3:6]) <= exposed[:, 2])
        adjusted = np.c_[interpolated, cues[:, 1], interpolated * prior, cues[:, 3], interpolated * yaw, cues[:, 5]]

        def discharge(w, delay):
            count = t["guns"](w, delay)
            return np.c_[count > 0, count.clip(max=5) / 5]

        at_open = discharge(a, 0)
        assert np.array_equal(at_open, fresh[:, -2:])
        prev_fire = discharge(a, 32)
        fake_fire = discharge(alt[ix, a], 0)
        state_fire = np.c_[state, at_open]
        # Potential competing opponent in the previous blocked frame.
        # Both directions and firearm damage involving other players.
        candidates = np.arange(10)
        other_enemy = ((a[:, None] // 5) != candidates // 5) & (b[:, None] != candidates)
        prev_live = h[r, k - 1, :, 5] > 0
        visible = (view["possible"][r, k - 1, a] & other_enemy & prev_live).any(1)
        targeted = (view["possible"][r, k - 1, :, a] & other_enemy & prev_live).any(1)
        hits = t["contacts"](a, b)
        divided = np.c_[visible, targeted, hits]

        motion = np.c_[base, move]
        full = np.c_[motion, turn]
        controlled = np.c_[full, fresh, entry]

        def auxiliary(w, at, delay):
            other_player = (np.arange(10) != b[:, None]) & ((w[:, None] // 5) != (np.arange(10) // 5))
            opponent = other_player & (h[r, at, :, 5] > 0)
            outward = (view["possible"][r, at, w] & opponent).any(1)
            inward = (view["possible"][r, at, :, w] & opponent).any(1)
            return np.c_[outward, inward, t["contacts"](w, b, delay)]

        now_other = auxiliary(a, k, 0)
        wrong_other = auxiliary(alt[ix, a], k, 0)
        earlier_wrong = auxiliary(earlier_alt[ix, a], k - 1, 32)
        np.testing.assert_array_equal(auxiliary(a, k - 1, 32), divided)
        return dict(
            frozen=frozen,
            pre_view=np.c_[prepared, divided[:, :2]],
            pre_damage=np.c_[prepared, divided[:, 2:]],
            pre_false=np.c_[prepared, earlier_wrong],
            rival=np.c_[state_fire, now_other],
            rival_view=np.c_[state_fire, now_other[:, :2]],
            rival_damage=np.c_[state_fire, now_other[:, 2:]],
            rival_wrong=np.c_[state_fire, wrong_other],
            rival_old=np.c_[state_fire, divided],
            rival_both=np.c_[state_fire, now_other, divided],
            prepared=prepared,
            pre_cue=np.c_[prepared, cues[:, :6]],
            pre_wrong=np.c_[prepared, other_source[:, :6]],
            pre_lag=np.c_[prepared, lag[:, :6]],
            pre_step=np.c_[prepared, cues[:, [0, 2, 4]]],
            pre_gun=np.c_[prepared, cues[:, [1, 3, 5]]],
            pre_any=np.c_[prepared, reach_free],
            pre_interp=np.c_[prepared, adjusted],
            pre_simple=np.c_[prepared, cues[:, :2]],
            pre_release=np.c_[prepared, prev_fire],
            competing=np.c_[prepared, divided],
            competing_fire=np.c_[prepared, divided, prev_fire],
            competing_cue=np.c_[prepared, divided, cues[:, :6]],
            state_fire=state_fire,
            state_lag=np.c_[state, prev_fire],
            state_wrong=np.c_[state, fake_fire],
            state=state,
            base=base,
            motion=motion,
            full=full,
            entry=np.c_[full, entry],
            fresh=np.c_[full, fresh],
            control=controlled,
            no_gun=np.c_[full, fresh[:, :6], entry],
            no_speed=np.c_[full, fresh[:, [0, 1, 4, 6, 7]], entry],
            no_short=np.c_[full, fresh[:, [2, 3, 5, 6, 7]], entry],
            shift=np.c_[full, shift, entry],
            cue=np.c_[controlled, cues],
            lag=np.c_[controlled, lag],
            wrong=np.c_[controlled, wrong],
            step=np.c_[controlled, cues[:, ::2]],
            gun=np.c_[controlled, cues[:, 1::2]],
        )

    left, right = side(i, j, 0), side(j, i, 1)
    t["extra_t"] = left["rival"][:, -4:].any(1)
    t["extra_ct"] = right["rival"][:, -4:].any(1)
    t["competing"] = np.where(t["guns"](i, 32) > 0, left["competing"][:, -4:].any(1), right["competing"][:, -4:].any(1))
    t["step"] = (left["step"][:, -4] + right["step"][:, -4]) > 0
    t["gun"] = (left["gun"][:, -4] + right["gun"][:, -4]) > 0
    t["pooled"] = np.c_[left["control"] + right["control"], np.exp(-norm(h[r, k, i, :3] - h[r, k, j, :3]) / 700)]
    return {key: left[key] - right[key] for key in left}


def audit(t):
    r, k, i, j = [t[key] for key in ("r", "k", "i", "j")]
    # Independent pause labels from the cached first-positive-HP parser.
    v = k == 8
    lag = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    x = lag[r, i, j]
    y = lag[r, j, i]
    a = np.where(x > 0, x, 999)
    b = np.where(y > 0, y, 999)
    np.testing.assert_array_equal(np.minimum(np.minimum(a, b), 129)[v], np.minimum(t["lag"], 129)[v])
    active = v & (t["lag"] <= 128)
    np.testing.assert_array_equal((a < b)[active], t["side"][active])
    shots = np.load(OUT / "fireclock-local.npz")["counts"]
    for player in (i, j):
        for age in range(3):
            np.testing.assert_array_equal(t["guns"](player, age * 32)[v], shots[r[v], -1 - age, player[v]])


def fit(d, t, forms, use, known):
    from concurrent.futures import ThreadPoolExecutor

    from commitjoint16 import fitlog

    r = t["r"]
    folds = list(partners(d, r, 0, "both", True))
    np.testing.assert_array_equal(sum(b.astype(int) for _, b in folds), np.ones(len(r)))

    def predict(key):
        x = forms[key]
        y = t["side"]
        p = np.zeros(len(y))
        for train, test in folds:
            selected = train & known
            m = fitlog(x[selected], y[selected], 0.1)
            p[test] = m.predict_proba(x[test])[:, 1]
        return p

    with ThreadPoolExecutor(2) as pool:
        bank = dict(zip(forms, pool.map(predict, forms)))
    # Hold the engagement model fixed across all direction tests.
    # Never use future contact as an input.
    hazard = np.zeros(len(r))
    x = t["pooled"]
    for train, test in folds:
        selected = train & use
        m = fitlog(x[selected], known[selected], 0.1)
        hazard[test] = m.predict_proba(x[test])[:, 1]
    return bank, hazard


def score(d, t, pred, hazard, use, known):
    rows = []
    r = t["r"]
    quiet = t["fired"] >= 32
    first = t["row"]
    order = np.flatnonzero(use)
    order = order[np.argsort(t["time"][order], kind="stable")]
    pick = order[np.unique(first[order], return_index=True)[1]]
    early = np.zeros_like(use)
    early[pick] = True
    recent_t = t["guns"](t["i"], 0) > 0
    recent_ct = t["guns"](t["j"], 0) > 0
    prior_t = t["guns"](t["i"], 32) > 0
    prior_ct = t["guns"](t["j"], 32) > 0
    scopes = dict(
        first=early,
        one_fired=use & (recent_t != recent_ct),
        one_threat=use & (t["extra_t"] != t["extra_ct"]),
        one_prior=use & (prior_t != prior_ct),
        one_prior_contested=use & (prior_t != prior_ct) & t["competing"],
        one_prior_alone=use & (prior_t != prior_ct) & ~t["competing"],
        one_prior_fresh=(t["prior"] >= 64) & (prior_t != prior_ct),
        all=use,
        anchor=use & (t["k"] == 8),
        first_wall=use & t["wall"] & ~t["reopen"],
        mutual=use & t["both"],
        quiet=use & quiet,
        both_quiet=use & quiet & t["both"],
        step=use & t["sound"] & t["step"],
        gun=use & t["gun"],
        swappable=use & t["swap"],
        one_moves=use & t["opener"],
    )
    tests = [
        ("prepared", "frozen"),
        ("pre_cue", "prepared"),
        ("pre_cue", "pre_wrong"),
        ("pre_cue", "pre_lag"),
        ("pre_cue", "pre_gun"),
        ("pre_cue", "pre_step"),
        ("pre_cue", "pre_any"),
        ("pre_cue", "pre_interp"),
        ("pre_cue", "pre_simple"),
        ("pre_cue", "pre_release"),
        ("pre_release", "prepared"),
        ("competing", "prepared"),
        ("competing", "pre_view"),
        ("competing", "pre_damage"),
        ("competing", "pre_false"),
        ("rival", "state_fire"),
        ("rival", "rival_view"),
        ("rival", "rival_damage"),
        ("rival", "rival_wrong"),
        ("rival", "rival_old"),
        ("rival_both", "rival"),
        ("competing_fire", "competing"),
        ("competing_fire", "pre_release"),
        ("competing_cue", "competing"),
        ("state_fire", "state"),
        ("state_fire", "state_lag"),
        ("state_fire", "state_wrong"),
        ("state_fire", "control"),
        ("state", "frozen"),
        ("base", "state"),
        ("motion", "base"),
        ("full", "motion"),
        ("entry", "full"),
        ("control", "fresh"),
        ("control", "full"),
        ("control", "base"),
        ("control", "no_gun"),
        ("control", "no_speed"),
        ("control", "no_short"),
        ("control", "shift"),
        ("cue", "control"),
        ("cue", "lag"),
        ("cue", "wrong"),
        ("cue", "gun"),
        ("cue", "step"),
    ]
    y = t["side"]

    def error(p):
        return (p * hazard - (known & y)) ** 2 + ((1 - p) * hazard - (known & ~y)) ** 2 + (hazard - known) ** 2

    losses = {key: error(p) for key, p in pred.items()}
    for scope, eligible in scopes.items():
        keep = eligible & known
        result = y[keep]
        compare = bootstrap(d, r[keep])
        full = bootstrap(d, r[eligible])
        for model, ref in tests:
            if scope not in ("all", "anchor", "first") and (model, ref) not in (
                ("pre_cue", "prepared"),
                ("pre_cue", "pre_gun"),
                ("pre_cue", "pre_step"),
                ("competing_fire", "competing"),
                ("rival", "state_fire"),
                ("state_fire", "state"),
                ("state_fire", "state_wrong"),
                ("control", "base"),
                ("cue", "control"),
                ("cue", "wrong"),
            ):
                continue
            p, q = pred[model][keep], pred[ref][keep]
            better = full(losses[ref][eligible] - losses[model][eligible])
            loss = (p - result) ** 2
            baseline = (q - result) ** 2
            rows.append(
                dict(
                    scope=scope,
                    model=model,
                    ref=ref,
                    n=eligible.sum(),
                    pairs=len(p),
                    ties=t["tie"][eligible].sum(),
                    t_first=result.mean(),
                    opener_first=(result == t["t_opens"][keep]).mean() if scope == "one_moves" else np.nan,
                    shooter_first=(result == recent_t[keep]).mean()
                    if scope == "one_fired"
                    else ((result == prior_t[keep]).mean() if scope.startswith("one_prior") else np.nan),
                    shooter_pred=np.where(prior_t[keep], p, 1 - p).mean()
                    if scope.startswith("one_prior")
                    else (np.where(recent_t[keep], p, 1 - p).mean() if scope == "one_fired" else np.nan),
                    threatened_first=(result == t["extra_t"][keep]).mean() if scope == "one_threat" else np.nan,
                    brier=loss.mean(),
                    base=baseline.mean(),
                    accuracy=((p >= 0.5) == result).mean(),
                    reference=((q >= 0.5) == result).mean(),
                    **compare(baseline - loss),
                    joint=losses[model][eligible].mean(),
                    joint_gain=better["gain"],
                    joint_low=better["low"],
                    joint_high=better["high"],
                )
            )
    return pd.DataFrame(rows)


def main():
    d, h = development()[:2]
    t, view, rays = setup(d, h)
    audit(t)
    forms = features(d, h, t, view, rays)
    use = t["prior"] >= 32
    known = use & (t["lag"] <= 128) & ~t["tie"]
    pred, hazard = fit(d, t, forms, use, known)
    result = score(d, t, pred, hazard, use, known)
    result.to_csv(OUT / "focalcue.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
