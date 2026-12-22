"""Malachite. Which bearing does a teammate turn toward after contact?

Development only. The forecast and sampling cutoff is the end of the
first fresh opposing preplant firearm damage tick per Labradorite,
repeated wound clocks allowed. Retain each quiet helper with a single
off-axis anonymous gun report (Side, 7993). Initial (3382) requires
a gun emission within 2000 units at the wound itself, no nearby gun
emission on the preceding 31 ticks, and no sampled potential opponent
screen in [-32,-16,-8,0]. Proxies cannot establish hearing, communication,
source recognition, intent or a cause of movements. No future filtering.

Extract anonymous helper yaw, XY, HP for every tick -40..40 from the
83 development demos only. Cross-check every previously sampled offset.
After death, round end or missing observations count no further motion.
Angular speed is the wrapped change since the preceding tick, clipped
at 10 degrees per tick to limit isolated snaps. A positive signed rate means
moving in the gun sector's direction without requiring it to be reached.

Primary fixed before scoring. Within Initial compare each helper's mean
signed angular speed on ticks +13..24 versus +1..12, assigning equal
weight to all opportunities. Validate a possible step in this trajectory
by selecting the first tick of the largest increase between adjacent
eight-tick means in training, then measuring that same jump on held
clocks. Search ticks 1..25. Control the preceding window by shifting
both means 32 ticks earlier. Also test the bearing of the hurt ally,
a different ally, previous travel direction, flipped reports, delayed
or earlier exposures. The other ally is the cyclic next living helper.
Random sign control independently mirrors reports with p=.5. Intervals
resample whole series with held fits fixed. Splits overlap.

Additional reaction tests. Scores use the first 25-degree excursion in
+1..32 from yaw at impact. Late requires the first crossing in +13..32,
Early in +1..12. Other timing stays in the no-event class. Outcomes use
three-way summed Brier for the two yaw sides or neither. Fit direction,
onset and prior-placebo contrasts on identical initial helpers using
outer training folds only. Geometry includes previous gun, view, stance,
turn, velocity, trajectory and the wounded teammate's exact bearing, range,
yaw and static map probes. All models know unsigned report magnitude.
Signed adds signed bearing terms. Sign controls preserve other inputs.
No enemy position or identity enters the forecasts. Clock examples
use 1-based player slots. Calibration and lead rows use the first qualifying
alert per round per threshold and highest confidence to break ties.

Exploratory subgroups. Off and Along restrict the hurt teammate to a
bearing 15..165 degrees from the current view, then split by opposite
or matching sign with the gun report. Still requires under 3 degrees
drift across every observed tick back to -16. Advancing means over 8
units displacement in the preceding 8 ticks. Hidden means the victim
has no current potential opponent screen. Isolated is Still with no
other nominal steps in -31..0. Close uses exp(-distance/650) > .4.
Prior shifts the primary 12-tick contrast 25 ticks earlier. Until rows
set all further yaw changes to zero from the indicated competing event.
Both combines any death with personal fire or received damage. Ally adds
friendly fire events. Other adds any other player's gunfire excluding
the wound source. No eligibility depends on any of these later events.

Burst checks use same-shooter truth for diagnostics only. Require the
wound shooter to be the sole player with a discharge in ticks -31..0
in the demo round. Study earlier bursts starting 6..24 ticks before
impact. Compare the held jump at the estimated time after first
discharge to the same jump after damage on the same helpers. Bearings
remain frozen at the wound. An earlier discharge need not have been
audible and these checks are conditional on a later wound.

Raw removes angular clipping. Versus_victim subtracts the primary
contrast signed by the teammate direction from that signed by the gun.
Jump_net subtracts the earlier placebo jump on the same clocks.
After inspecting the primary results, Delayed restricts the jump
search to ticks 13..25 to keep both windows strictly after injury.
This is a sensitivity test on the same data. Reframed signs the
wound bearing from the heading 16 ticks before impact for comparison.
Residual rows give the signed-sector and raw-direction speed-contrast
cross-product after separate outer-fold projections on the unsigned
features. Scale is the mean squared residual of sector sign. They
describe conditional association, not a causal effect. Change and
Prior regression scores are MSE for the speed contrast without
multiplication by gun direction. Flip randomly mirrors reports. Other
replaces the sign with the direction to another teammate. Misplaced
uses that ally's bearing to the victim. Peer uses their gun report.
The paired contrast means speed in degrees per tick. Positive score
gains favor the model over the indicated reference. Strict refits exclude
both teams, event and map, Teams excludes teams and event. Descriptive
situations and subgroup scores are exploratory. Trade and Hit are final
Labradorite outcomes within 128 ticks, independent of the turn label.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, norm
from fireclock16 import DemoParser, sources
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import A, base, cosine, load, sine, unsigned, wrap
from peonycue16 import slot
from varisciteview16 import ridge

FILE = OUT / "malachitecue-local.npz"
OFF = np.arange(-40, 41)


def poses(path, name, c, ids):
    df = c["f"].iloc[ids]
    key = name.replace("/", "_")
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start, end = bounds[df["round"].to_numpy() - 1].T
    tick = c["tick"][ids, None] + OFF
    live = tick <= end[:, None]
    fields = ["X", "Y", "yaw", "health"]
    p = DemoParser(str(path)).parse_ticks(["team_num", *fields], ticks=np.unique(np.r_[start, tick[live]]).tolist())
    p = p[p.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert p.index.is_unique
    table = {}
    for when in np.unique(start):
        u = p.loc[when]
        players = [sorted(u.index[(u.team_num == side) & (u.health > 0)]) for side in (2, 3)]
        assert list(map(len, players)) == [5, 5]
        table[when] = players[0] + players[1]
    uid = np.array([table[k][i] for k, i in zip(start, c["j"][ids], strict=True)], np.uint64)
    rows = pd.MultiIndex.from_arrays([tick.ravel(), np.repeat(uid, len(OFF))])
    pos = p.reindex(rows)[fields].fillna(0).to_numpy("f").reshape(len(ids), len(OFF), 4)
    pos[~live] = 0
    return pos


def check(c, ids, p):
    use = abs(c["off"]) <= 40
    q = c["p"][ids][:, use][:, :, [0, 1, 3, 5]]
    u = p[:, OFF.searchsorted(c["off"][use])]
    np.testing.assert_array_equal(q, u)


def series():
    t, c = load()
    g = c["g"]
    c.update(r=t["r"][g], tick=t["tick"][g])
    guns = c["audio"][:, 1, 0]
    cue = A[guns.argmax(1)]
    take = c["ok"] & (guns.sum(1) == 1) & (abs(cue) >= 30) & (abs(cue) <= 150)
    ids = np.where(take)[0]
    assert len(ids) == 7993
    src = c["f"].iloc[ids]
    tag = src.series.astype(str) + "/" + src.demo
    keys = {k: c[k][ids] for k in ["r", "tick", "j"]}
    if not FILE.exists():
        paths = {name: path for path, name in sources() if name in set(tag)}
        out = np.zeros((len(ids), len(OFF), 4), "f")
        for i, name in enumerate(sorted(set(tag))):
            chosen = np.where(tag == name)[0]
            z = poses(paths[name], name, c, ids[chosen])
            check(c, ids[chosen], z)
            out[chosen] = z
            if i % 10 == 0:
                print(i, len(chosen), len(paths), flush=True)
        np.savez(FILE, **keys, offset=OFF, pos=out)
    with np.load(FILE) as bank:
        for k, value in keys.items():
            np.testing.assert_array_equal(value, bank[k])
        np.testing.assert_array_equal(OFF, bank["offset"])
        pos = bank["pos"]
    check(c, ids, pos)
    print("clocks", len(pos), "missing prior", (pos[:, :41, 3] <= 0).sum(), flush=True)
    return t, c, ids, pos, cue[ids]


def setup():
    t, c, ids, pos, cue = series()
    motion, screen, h = base(t, c)
    g = c["g"][ids]
    yaw = pos[:, :, 2]
    ok = pos[:, :, 3] > 0
    center = OFF.searchsorted(0)
    assert ok[:, center].all()
    valid = ok[:, 1:] & ok[:, :-1]
    change = np.where(valid, wrap(np.diff(yaw.astype(float), axis=1)), 0)
    speed = change.clip(-10, 10)
    age = OFF[1:]
    # Align from the very same listener's absolute view at impact.
    ref = yaw[:, center]
    rel = h["rel"][ids]
    mate = c["p"][t["wrong"][ids], 5, :2]
    other = wrap(angle(mate - pos[:, center, :2]) - ref)
    drive = pos[:, center, :2] - pos[:, center - 8, :2]
    heading = wrap(angle(drive) - ref)
    active = norm(drive) > 8
    signs = np.sign(cue)
    perm = np.random.default_rng(16).choice([-1, 1], size=len(cue))
    initial = c["initial"][ids] & c["clear"][ids]
    flat = (np.abs(wrap(ref[:, None] - yaw[:, center - 16 : center])) < 3).all(1)
    wall = c["front"][ids]
    far = (abs(rel) >= 15) & (abs(rel) <= 165)
    opposite = far & (signs * rel < 0)
    side = t["side"][g]
    frame = c["f"].iloc[ids].reset_index(drop=True)
    sub = dict(
        initial=initial,
        all=np.ones_like(initial),
        earlier=~c["initial"][ids] & c["clear"][ids],
        off=initial & opposite,
        along=initial & far & (signs * rel > 0),
        still=initial & flat,
        advancing=initial & active,
        stopped=initial & ~active,
        away=initial & active & (heading * signs < 0),
        hidden=initial & ~wall,
        observed=initial & wall,
        isolated=initial & flat & c["silent"][ids],
        central=initial & (abs(cue) >= 60) & (abs(cue) <= 120),
        quiet=initial & c["silent"][ids],
        T=initial & (side == 0),
        CT=initial & (side == 1),
        close=initial & (h["near"][ids] > 0.4),
        distant=initial & (h["near"][ids] <= 0.4),
    )
    for name in sorted(set(frame["map"])):
        sub[name] = initial & (frame["map"].to_numpy() == name)
    directions = dict(
        gun=signs, victim=np.sign(rel), peer=np.sign(other), flight=np.sign(heading) * active, flip=signs * perm
    )
    zone = slice(center + 1, center + 33)
    delta = wrap(yaw[:, zone] - ref[:, None])
    sharp = (abs(delta) >= 25) & ok[:, zone]
    lead = np.where(sharp, OFF[zone], 999).min(1)
    net = np.sign(delta[np.arange(len(ref)), sharp.argmax(1)]) * (lead <= 32)
    late = net * (lead >= 13)
    early = net - late
    y = dict(late=late, early=early, turn=net)
    print("coverage", [(name, int(q.sum())) for name, q in sub.items()], flush=True)
    data = dict(
        f=frame,
        sub=sub,
        directions=directions,
        delta=change,
        speed=speed,
        age=age,
        folds=t["folds"],
        group=t["group"][g],
        g=g,
        cue=cue,
        rel=rel,
        sign=signs,
        perm=perm,
        turn=net,
        lead=lead,
        yaw=yaw,
        y=y,
        ids=ids,
        ref=ref,
        stamp=t["tick"][g],
        r=t["r"][g],
        ally=t["v"][g],
        actor=c["j"][ids],
        attacker=t["k"][g],
        gun=c["shot"][ids],
        hit=c["hit"][ids],
        trade=c["y"]["trade"][ids],
        death=c["lost"][ids],
        fell=c["victim_fell"][ids],
        finish=c["killed"][ids],
    )
    return data, t, c, motion, screen, h


def intervals(z, start, stop, shift=0, key="speed"):
    lag = z["age"] - shift
    use = (lag >= start) & (lag <= stop)
    assert use.sum() == stop - start + 1
    return z[key][:, use].mean(1)


def contrast(z, out):
    f = z["f"]
    directions = z["directions"]
    for shift, name in [(0, "main"), (-25, "prior"), (8, "later")]:
        a = intervals(z, 1, 12, shift)
        b = intervals(z, 13, 24, shift)
        for label, m in z["sub"].items():
            if name != "main" and label not in ("initial", "off", "along", "earlier"):
                continue
            for actor, sign in directions.items():
                if label not in ("initial", "off", "along", "away", "still") and actor != "gun":
                    continue
                change = (sign * (b - a))[m]
                out.append(
                    dict(
                        scope=label,
                        task=name,
                        model=actor,
                        n=int(m.sum()),
                        old=(sign * a)[m].mean(),
                        score=(sign * b)[m].mean(),
                        gain=change.mean(),
                        **stats(f.iloc[m], change),
                    )
                )
    for label in ("initial", "still", "off", "earlier", "isolated", "observed", "hidden"):
        m = z["sub"][label]
        velocity = intervals(z, 13, 24) - intervals(z, 1, 12)
        raw = intervals(z, 13, 24, key="delta") - intervals(z, 1, 12, key="delta")
        for name, effect in [
            ("versus_victim", velocity * (z["sign"] - directions["victim"])),
            ("raw", raw * z["sign"]),
            ("uncertain", velocity * (z["sign"] - directions["flip"])),
        ]:
            out.append(
                dict(
                    scope=label,
                    task="sensitivity",
                    model=name,
                    n=m.sum(),
                    gain=effect[m].mean(),
                    **stats(f.iloc[m], effect[m]),
                )
            )
    for label in ("initial", "still", "off", "earlier", "isolated", "observed", "hidden"):
        if label not in z["sub"]:
            continue
        m = z["sub"][label]
        for k in range(-31, 40, 4):
            v = intervals(z, k, k + 3)[m] * z["sign"][m]
            out.append(
                dict(
                    scope=label,
                    task="trajectory",
                    model="gun",
                    n=m.sum(),
                    tick=k,
                    score=v.mean(),
                    **stats(f.iloc[m], v),
                )
            )


def jump(z, out, late=False):
    # k is the first tick contributing to the later of these windows.
    gap = np.column_stack([intervals(z, k, k + 7) - intervals(z, k - 8, k - 1) for k in range(1, 26)])
    old = np.column_stack([intervals(z, k - 32, k - 25) - intervals(z, k - 40, k - 33) for k in range(1, 26)])
    idx = z["group"]
    initial = z["sub"]["initial"]
    for split, folds in z["folds"].items():
        selected = np.full(len(idx), -1)
        for tr, te in folds:
            train = tr[idx] & initial
            diff = gap[train] * z["sign"][train, None]
            start = 12 if late else 0
            selected[te[idx]] = start + diff.mean(0)[start:].argmax()
        assert selected.min() >= 0
        k = selected + 1
        z.setdefault("delayed" if late else "jump", {})[split] = k
        j = np.arange(len(idx))
        for key in ("initial", "off", "along", "earlier", "still", "isolated", "observed", "hidden", "T", "CT"):
            if split != "strict" and key != "initial":
                continue
            m = z["sub"][key]
            for actor in ["gun", "victim", "flip", "reframed"]:
                if key not in ("initial", "off", "along") and actor != "gun":
                    continue
                sign = (
                    np.sign(wrap(z["ref"] + z["cue"] - z["yaw"][:, 24]))
                    if actor == "reframed"
                    else z["directions"][actor]
                )
                gain = gap[j, selected] * sign
                earlier = old[j, selected] * sign
                for task, d in [("jump", gain), ("jump_net", gain - earlier)]:
                    out.append(
                        dict(
                            scope=key,
                            task=task.replace("jump", "delayed") if late else task,
                            split=split,
                            model=actor,
                            n=m.sum(),
                            tick=np.median(k[m]),
                            low=k[m].min(),
                            high=k[m].max(),
                            old=earlier[m].mean(),
                            score=gain[m].mean(),
                            gain=d[m].mean(),
                            **stats(z["f"].iloc[m], d[m]),
                        )
                    )


def designs(z, t, c, motion, screen, h):
    ids = z["ids"]
    cue = z["cue"]
    g = z["g"]
    rel = z["rel"]
    hist = c["audio"][ids]
    # Offer the same nonlinear magnitude and orientation basis to ally
    # and gun directions. Exact allied bearing complements coarse bins.
    glance = hist[:, 1, 0]
    reach = h["near"][ids]
    front = h["front"][ids]
    x = z["yaw"]
    prior = np.column_stack([wrap(x[:, 40] - x[:, 40 - k]) for k in [1, 2, 3, 4, 8, 12, 16, 24, 32]])
    fast = np.clip(prior[:, 2] / 10, -1, 1)
    travel = h["lateral"][ids]
    current = np.c_[
        motion[ids],
        screen[ids],
        unsigned(glance),
        z["sub"]["initial"],
        z["sub"]["still"],
        c["silent"][ids],
        np.clip(prior / 10, -1, 1),
        np.clip(abs(prior) / 10, 0, 1),
    ]
    # Screen and step controls are pre-contact. Current status excludes
    # onward player motions, actual damage credit or the true attacker.
    for r in [hist[:, 0, 0], hist[:, 0, 1:].any(1), hist[:, 1, 1:].any(1)]:
        current = np.c_[current, r.any(1), (r * sine(A)).sum(1), (r * cosine(A)).sum(1)]
    ally = wrap(np.round(rel / 30) * 30)

    def terms(a):
        s = np.sign(a)
        return np.c_[
            s,
            sine(a),
            s * (abs(a) < 60),
            s * (abs(a) > 120),
            s * front,
            s * reach,
            s * fast,
            s * travel,
            sine(a) * reach,
            sine(a) * front,
            sine(a) * fast,
            sine(a) * travel,
        ]

    full = np.c_[current, terms(ally), terms(rel)]
    # Random mirrors preserve exactly each helper's absolute gun angle.
    other = wrap(angle(t["anchor"][g, :2] - c["p"][t["wrong"][ids], 5, :2]) - c["yaw"][t["wrong"][ids]])
    alternate = c["audio"][t["wrong"][ids], 1, 0]
    peer = A[alternate.argmax(1)] * alternate.any(1)
    return dict(
        unsigned=full,
        signed=np.c_[full, terms(cue)],
        flip=np.c_[full, terms(cue * z["perm"])],
        other=np.c_[full, terms(z["directions"]["peer"] * abs(cue))],
        misplaced=np.c_[full, terms(other)],
        peer=np.c_[full, terms(peer)],
        coarse=np.c_[full, np.sign(cue)],
        motion=current,
    )


def predictions(z, t, c, motion, screen, h):
    # Each sign can have probability mass and both share a null.
    outcomes = list(z["y"])
    vx = np.column_stack([z["y"][key] for key in outcomes])
    p = intervals(z, 1, 12)
    q = intervals(z, 13, 24)
    contrast = q - p
    placebo = intervals(z, -12, -1) - intervals(z, -24, -13)
    y = np.c_[vx > 0, vx < 0, contrast, placebo, z["sign"]].astype(float)
    n = len(outcomes)
    z["raw"] = dict(change=contrast, prior=placebo)
    bank = {}
    for model, x in designs(z, t, c, motion, screen, h).items():
        assert np.isfinite(x).all()
        preds = ridge(x, y, z["sub"]["initial"], z["group"], z["folds"], 65, True)
        for split, a in preds.items():
            local = dict(change=a[:, -3], prior=a[:, -2], bearing=a[:, -1].clip(-1, 1))
            for k, key in enumerate(outcomes):
                mass = a[:, [k, k + n]].clip(0, 1)
                mass /= np.maximum(1, mass.sum(1, keepdims=True))
                local[key] = np.c_[mass, 1 - mass.sum(1)]
            bank[split, model] = local
    return bank


def losses(z, model, key):
    q = model[key]
    if key in z["raw"]:
        return (q - z["raw"][key]) ** 2
    x = z["y"][key]
    return ((q - np.c_[x > 0, x < 0, x == 0]) ** 2).sum(1)


def regress(z, bank, out):
    for split in z["folds"]:
        model = bank[split, "signed"]
        for ref in ["unsigned", "flip", "other", "peer", "misplaced", "coarse", "motion"]:
            for key in [*z["y"], *z["raw"]]:
                l = losses(z, model, key)
                old = losses(z, bank[split, ref], key)
                scopes = ["initial"]
                if ref == "unsigned" and key in ("late", "early", "change"):
                    scopes.extend(["off", "along", "still", "isolated", "hidden", "observed"])
                for scope in scopes:
                    m = z["sub"][scope]
                    diff = (old - l)[m]
                    out.append(
                        dict(
                            task=key,
                            scope=scope,
                            split=split,
                            model="signed",
                            ref=ref,
                            n=m.sum(),
                            old=old[m].mean(),
                            score=l[m].mean(),
                            gain=diff.mean(),
                            **stats(z["f"].iloc[m], diff),
                        )
                    )
        # A residual cross-product against signed sector after removing stance
        # and victim angle from BOTH the response and the gun report.
        blind = bank[split, "unsigned"]
        residual = z["sign"] - blind["bearing"]
        for key, v in z["raw"].items():
            for scope in ("initial", "off", "along", "still", "isolated"):
                m = z["sub"][scope]
                x = residual[m]
                y = (v - blind[key])[m]
                diff = x * y
                out.append(
                    dict(
                        task="residual_" + key,
                        scope=scope,
                        split=split,
                        model="signed",
                        ref="unsigned",
                        n=m.sum(),
                        gain=diff.mean(),
                        scale=(x * x).mean(),
                        **stats(z["f"].iloc[m], diff),
                    )
                )


def alerts(z, bank, out):
    initial = z["sub"]["initial"]
    for key in ["early", "late", "turn"]:
        for model in ["signed", "unsigned", "flip"]:
            p = bank["strict", model][key]
            sign = z["sign"]
            target = z["y"][key]
            f = np.where(sign > 0, p[:, 0], p[:, 1])
            for threshold in [0.15, 0.25, 0.35]:
                q = np.lexsort((-f, z["stamp"], z["r"]))
                q = q[initial[q] & (f[q] >= threshold)]
                a = q[np.unique(z["r"][q], return_index=True)[1]]
                if not len(a):
                    continue
                right = a[target[a] == sign[a]]
                out.append(
                    dict(
                        scope="call",
                        split="strict",
                        task=key,
                        model=model,
                        threshold=threshold,
                        n=len(a),
                        expected=f[a].sum(),
                        events=len(right),
                        away=(target[a] == -sign[a]).sum(),
                        tick=np.median(z["lead"][right]) if len(right) else np.nan,
                        hits=(z["hit"][right] < 999).sum(),
                        trades=z["trade"][right].sum(),
                    )
                )


def audit(z, out):
    for label, m in z["sub"].items():
        sign = z["sign"]
        counts = []
        for key in z["y"]:
            v = z["y"][key]
            good = (v == sign) & m
            counts.append(
                dict(
                    scope=label,
                    task="observe_" + key,
                    model="gun",
                    n=m.sum(),
                    events=good.sum(),
                    away=(m & (v == -sign)).sum(),
                    tick=np.median(z["lead"][good]) if good.any() else np.nan,
                    hits=(z["hit"][good] < 999).sum(),
                    trades=z["trade"][good].sum(),
                    gain=(v[m] * sign[m]).mean(),
                    **stats(z["f"].iloc[m], v[m] * sign[m]),
                )
            )
        out.extend(counts)
    lead = z["lead"]
    for name in ("initial", "still", "off", "along", "earlier", "isolated"):
        m = z["sub"][name]
        for k in range(1, 33, 4):
            hit = m & (lead >= k) & (lead < k + 4)
            score = hit * z["sign"] * z["turn"]
            out.append(
                dict(
                    scope=name,
                    task="onset",
                    model="gun",
                    tick=k,
                    n=m.sum(),
                    events=(score > 0).sum(),
                    away=(score < 0).sum(),
                    gain=score[m].mean(),
                    **stats(z["f"].iloc[m], score[m]),
                )
            )


def burst(z, c, out):
    # Unambiguous single-emitter bursts. Timing alignment is a
    # diagnostic and does not enter any forecast or eligibility.
    r = z["r"]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    raw = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    n = hi - lo
    k = np.repeat(np.arange(len(r)), n)
    events = np.arange(len(k)) + (lo - n.cumsum() + n)[k]
    lag = z["stamp"][k] - raw[events, 1]
    prior = (lag >= 0) & (lag < 32)
    shooter = raw[events, 2] == z["attacker"][k]
    mixed = np.bincount(k[prior & ~shooter], minlength=len(r)) > 0
    end = np.bincount(k[(lag == 0) & shooter], minlength=len(r)) > 0
    age = np.zeros(len(r), int)
    use = prior & shooter
    np.maximum.at(age, k[use], lag[use])
    eligible = ~mixed & end & c["clear"][z["ids"]]
    align = eligible & (age >= 6) & (age <= 24)
    choice = np.where(align, age, 0)
    i = np.arange(len(r))
    previous = z["yaw"][i, 40 - choice]
    rel = wrap(z["ref"] + z["cue"] - previous)
    unchanged = (rel * z["cue"] > 0) & (abs(rel) >= 25) & (abs(rel) <= 155)
    print("earlier bursts", align.sum(), (align & unchanged).sum(), flush=True)
    # Window k-8..k-1, then k..k+7. Age shifts both windows earlier.
    v = np.c_[np.zeros(len(r)), np.cumsum(z["speed"], axis=1)]

    def estimate(tick):
        k = tick + 39
        return (v[i, k + 8] - 2 * v[i, k] + v[i, k - 8]) / 8 * z["sign"]

    for split, cut in z["jump"].items():
        wound = estimate(cut)
        gun = estimate(cut - choice)
        for name, m in [("burst", align), ("consistent", align & unchanged), ("long", align & (age >= 12))]:
            if m.sum() < 10:
                continue
            delta = (gun - wound)[m]
            out.append(
                dict(
                    scope=name,
                    task="burst",
                    model="gun",
                    split=split,
                    n=m.sum(),
                    tick=np.median(age[m]),
                    old=wound[m].mean(),
                    score=gun[m].mean(),
                    gain=delta.mean(),
                    **stats(z["f"].iloc[m], delta),
                )
            )


def censored(z, out):
    # Conservative secondary outcomes include every decision, with
    # zero contribution once another salient event could intervene.
    r = z["r"]
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    count = hi - lo
    k = np.repeat(np.arange(len(r)), count)
    ix = np.arange(len(k)) + (lo - count.cumsum() + count)[k]
    dt = raw[ix, 1] - z["stamp"][k]
    active = (dt >= 1) & (dt <= 40)
    k, dt = k[active], dt[active]
    i, j, gun, kind, hp = raw[ix[active], 2:].T

    def onset(selected):
        tick = np.full(len(r), 999)
        np.minimum.at(tick, k[selected], dt[selected])
        return tick

    death = onset((kind == 1) & (j >= 0))
    hurt = onset((kind == 0) & (hp > 0) & (j == z["actor"][k]))
    ally = onset((kind == 2) & (gun == 1) & (i >= 0) & (i // 5 == z["actor"][k] // 5))
    rival = onset((kind == 2) & (gun == 1) & (i >= 0) & (i != z["attacker"][k]))
    personal = np.minimum(hurt, z["gun"])
    final = np.minimum(personal, death)
    limits = dict(
        death=death,
        personal=personal,
        both=final,
        ally=np.minimum(final, ally),
        other=np.minimum(final, rival),
        victim=z["fell"],
    )
    for name, limit in limits.items():
        speed = z["speed"] * (z["age"][None, :] < limit[:, None])
        first = speed[:, (z["age"] > 0) & (z["age"] <= 12)].mean(1)
        later = speed[:, (z["age"] > 12) & (z["age"] <= 24)].mean(1)
        for scope in ["initial", "off", "along", "quiet", "still"]:
            m = z["sub"][scope]
            a = z["sign"][m] * first[m]
            b = z["sign"][m] * later[m]
            out.append(
                dict(
                    scope=scope,
                    task="until",
                    model=name,
                    n=m.sum(),
                    events=(limit[m] <= 24).sum(),
                    old=a.mean(),
                    score=b.mean(),
                    gain=(b - a).mean(),
                    **stats(z["f"].iloc[m], b - a),
                )
            )


def evidence(z, bank):
    f = bank["strict", "signed"]["late"]
    old = bank["strict", "unsigned"]["late"]
    side = z["sign"]
    p = np.where(side > 0, f[:, 0], f[:, 1])
    q = np.where(side > 0, old[:, 0], old[:, 1])
    correct = z["y"]["late"] == side
    off = z["sub"]["off"]
    for name, mask in [
        ("opposite trade", off & correct & z["trade"]),
        ("opposite hit", off & correct & (z["hit"] < 999)),
        ("opposite miss", off & ~correct),
        ("opposite retreat", off & (z["y"]["late"] == -side)),
        ("trade", correct & z["trade"] & (z["lead"] < z["gun"])),
        ("isolated", correct & z["sub"]["isolated"] & (z["hit"] < 999)),
        ("miss", (z["lead"] > 32) & (z["hit"] == 999)),
    ]:
        ids = np.flatnonzero(mask & z["sub"]["initial"])
        if not len(ids):
            continue
        j = ids[(p - 0.5 * q)[ids].argmax()]
        row = z["f"].iloc[j]
        e = z["yaw"][j]
        first = np.where(abs(wrap(e[40:73] - e[40])) >= 5)[0]
        print(
            name,
            row.demo,
            int(row["round"]),
            int(z["r"][j]),
            int(z["stamp"][j]),
            "helper ally shooter",
            slot(z["actor"][j]),
            slot(z["ally"][j]),
            slot(z["attacker"][j]),
            "bearing gun ally",
            np.round([z["cue"][j], z["rel"][j]], 1),
            "p",
            np.round([q[j], p[j]], 4),
            "yaw -16..32",
            np.round(e[24:73:4], 1),
            "first5 first25 fire hit kill died allyfall",
            first.min(initial=999),
            *[int(z[k][j]) for k in ("lead", "gun", "hit", "finish", "death", "fell")],
            "won",
            int(row.win == (z["actor"][j] < 5)),
            flush=True,
        )


def main():
    pack = setup()
    z = pack[0]
    out = []
    contrast(z, out)
    jump(z, out)
    jump(z, out, True)
    censored(z, out)
    burst(z, pack[2], out)
    bank = predictions(*pack)
    regress(z, bank, out)
    alerts(z, bank, out)
    audit(z, out)
    evidence(z, bank)
    df = pd.DataFrame(out)
    df.to_csv(OUT / "malachitecue.csv", index=False, float_format="%.10g")
    keep = (df.scope == "initial") & (
        (df.task == "main")
        | ((df.model == "gun") & (df.task == "jump"))
        | ((df.model == "signed") & (df.ref == "unsigned") & (df.split == "strict"))
    )
    print(
        df.loc[keep, ["task", "model", "split", "n", "tick", "old", "score", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
