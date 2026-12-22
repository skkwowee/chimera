"""Nephrite. Can a quiet helper's turn be forecast before motion starts?

Development only, exact preplant firearm injury clock, 64 Hz Malachite
yaw and Labradorite Initial subset. All 3382 helper opportunities face
one anonymous off-axis gun sector at the wound. No estimated nearby
gun on -31..-1, no helper shot or HP loss on -31..0, no estimated enemy
screen at -32,-16,-8,0. A wound can have several helpers. Both original
duelists and at least two helpers must be alive. No same-tick death.
No future survival, sight or response filters. Forecasts share friendly
motion, resources, stance, wall probes and anonymous activity. They
do not get real opposing poses, the shooter's identity or actual future
actions. Estimated emissions, screens and movements do not reveal actual
hearing, intent, awareness, communications or causal effects.

Fixed primary before scoring. Predict the signed change in yaw rate,
mean on +17..+38 minus mean on +1..+16 (degrees per tick). Clip each
wrapped increment to +/-10 degrees to suppress isolated snaps. Missing
motion, death and round end contribute zero. Compare strict outer-fold
MSE of Report vs Momentum. Both have exact past angular rates, ally
and victim posture and motion, unsigned gun angle and fresh step,
sight and timing flags. Only Report gets current gun side. Also score
a three-way Brier for increase above +0.5 degrees per tick, decrease
below -0.5 or neither. Rate outcome is after the wound, no part of
either outcome window enters a forecast. Pre is the same 38-tick
contrast shifted 39 ticks earlier, a descriptive placebo only.

Within-wound analysis takes one pair per injury with opposite gun signs.
Minimize differences in past angular rate, speed, side-neutral report
magnitude, distance and bearing to the wounded player. Use half the
difference between helpers (positive cue minus negative cue) as the
paired outcome. Prediction intervals resample whole series fixing fits.
Overlapping strict, teams and maps refits exclude both teams and event
plus map, both teams and event, or the map respectively. Additional
endpoints, thresholds, controls and slices are exploratory.

A strict start requires at most five degrees excursion in +1..16,
then a first excursion of >=25 degrees by +38. Earlier excursions,
missing records before onset, no turn, and early deaths without an
onset all remain in the denominator. Reset uses impulses through +16
for a mechanics-only diagnostic, never for forecast selection. Sign
the angular changes against the report, never the true enemy bearing.

A decrease in speed away from the report can produce positive angular
change without any turn toward it. Build and Ease rows separate these
two outcomes according to the final mean rate. Still needs under three
degrees prior yaw drift throughout -16..0. Isolated also excludes other
players' steps under the nominal radius rule. Following and Against
require an absolute rate above .5 in -7..0 signed toward the sector
or away. Off places the victim 15..165 degrees from the helper's view
on the other side from the gun. Equal_prior pairs differ by under .25
degrees per tick on both last 8 and last 16 ticks. Same_ally gives
both helpers the same yaw sign to the victim, in their own frames.
Base and first are the -15..0 and +1..16 windows. Last is +17..38.
Impulse compares +24..32 with +15..23, Placebo shifts by 32 ticks.

All fits use grouped ridge with outer training only. Prior omits the
new rate history and Subject adds bearing to Prior. Simple adds only
the report sign to Momentum. Mirror randomly reverses half the signs.
Peer uses another living helper's relative gun sector or zero if none.
Route uses the side of previous travel and Ally the bearing to the victim.
Minimal and Compact are sparse sensitivity checks with and without
direction, respectively. Positive gain reduces loss in forecast rows.
Net rows measure signed motion relative to gun side. Change loss is
MSE and categorical loss is summed Brier. For pairs, compare squared
errors in half-differences of rates or expected signed classes.

All screen comparisons are measurements after the forecast. Sample
+8,16,24,32,40,48,56,64,80,96,112,128. Use Salal walls, live masks,
approximate smoke, scope, flash and view angle. Require no enemy screen
on the first two samples and no personal gunshot through +16 as part
of the outcome only. View is first sampled sight of the original shooter
at +24 or later. Held freezes helper yaw at zero, Drifted extrapolates
the past eight ticks, Reset and Coast do the same at +16. Extrapolation
caps drift at 90 degrees. Keep all other observed positions, pitch,
visibility conditions and timing unchanged. Opened beats Held to this
screen. Distinct beats all four mechanical alternatives. Carry requires
a first sample after +38, earlier than both +16 alternatives and visible
at that same tick if frozen at +38. This comparison does not identify
the movement alternative a player would actually take. After requires
first discharge strictly after View and a gun hit on the shooter then or
later within 128 ticks. Returning further requires Opened, Paid adds
the helper's surviving trade. Trade always requires the original gun
attacker to kill the victim first. Neither a hit nor a trade requires
either side winning. Alarm rows select the highest score on the first
qualifying clock per round per threshold. Time is ticks since impact.

Update is a separate +38 forecast. Keep all living helpers without
firing through +38 and no sampled opposing screen through +32. Blind
uses current signals of movement and facing the victim. Body omits
turn history and adds the gun sign. Side adds gun sign to Blind. Aimed
adds alignment with the wound's anonymous gun sector. Mirror and Peer
reverse or substitute the direction. Far requires a first hit from
+102 through +128, at least one second after the update. Update
forecasts end at +128 including all shorter rounds. Neither +38 nor
later screen data enter any original wound forecast. Stale keeps
current turn and sign interactions but computes angular proximity to
the report at +16. Follow alerts give lead in ticks from +38.
Original call rows give lead in ticks from the injury.
"""

import numpy as np
import pandas as pd
from garnetcue16 import stats
from history16 import OUT, development
from labradoritecue16 import sine, wrap
from malachitecue16 import FILE, designs, intervals, setup
from peonycue16 import slot
from perception16 import frame
from salalbank16 import geometry
from varisciteview16 import ridge

CLOCK = np.array([8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128])


def sights(z):
    # Compute only outcomes. All helper forecasts are cut at the wound.
    sel = np.flatnonzero(z["sub"]["initial"])
    _, ix, uid = np.unique(z["g"][sel], return_index=True, return_inverse=True)
    rows = sel[ix]
    with np.load(OUT / "refugegrid-local.npz") as f:
        keys = pd.MultiIndex.from_arrays([f[k] for k in ("r", "tick", "i", "j")])
        ids = keys.get_indexer(pd.MultiIndex.from_arrays([z[k][rows] for k in ("r", "stamp", "attacker", "ally")]))
        assert ids.min() >= 0
        off = f["off"].searchsorted(CLOCK)
        np.testing.assert_array_equal(f["off"][off], CLOCK)
        x = f["x"][ids][:, off]
        t = (z["stamp"][rows, None] - f["start"][ids, None] + CLOCK) / 64
    geo = geometry(development()[0], x, z["r"][rows], t)
    a = z["actor"][sel]
    b = z["attacker"][sel]
    p = x[uid, :, a]
    q = x[uid, :, b]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["pos"][sel][:, 40 + CLOCK[:5], 2], p[:, :5, 3])
    point = geo[uid, :, a, b]
    now = point[:, :, 3] > 0
    wall = (point[:, :, 1] > 0) & (point[:, :, 2] == 0) & (p[:, :, 14] <= 0)
    other = np.arange(10)[None, :] // 5 != a[:, None] // 5
    any_screen = (geo[uid, :, a, :, 3].astype(bool) & other[:, None]).any(2)
    assert (any_screen | ~now).all()

    # Actual same-clock world and scope. Only helper yaw changes.
    def view(yaw):
        v = np.zeros((len(sel), len(CLOCK), 10, p.shape[-1]), "f")
        v[:, :, 0] = p
        v[:, :, 1] = q
        v[:, :, 0, 3] = yaw
        f = v.reshape(-1, 10, v.shape[3])
        return frame(f, f[:, :, 10] > 0)[1][:, 0, 1].reshape(len(sel), -1) & wall

    np.testing.assert_array_equal(view(p[:, :, 3]), now)
    previous = z["ref"][sel, None]
    hold = view(previous)
    full = view(previous + (z["last"][sel, None] * CLOCK).clip(-90, 90))
    # Keep through +16 as observed in this retrospective check.
    held16 = z["yaw"][sel, 56, None]
    rate = intervals(z, 9, 16)[sel, None]
    branch = view(held16)
    drift = view(held16 + (rate * (CLOCK - 16)).clip(-90, 90))

    def first(v):
        return np.where(v[:, 2:], CLOCK[2:], 999).min(1)

    fresh = ~any_screen[:, :2].any(1) & (z["gun"][sel] > 16)
    clock = first(now)
    ready = fresh & (clock < 999)

    def whole(x, fill=False):
        y = np.full(len(z["g"]), fill)
        y[sel] = x
        return y

    shot = z["gun"][sel]
    hit = z["hit"][sel]
    after = (clock < shot) & (hit >= shot) & (hit <= 128)
    gain = ready & (first(hold) > clock)
    roll = gain & (first(full) > clock)
    unique = roll & (first(branch) > clock) & (first(drift) > clock)
    # Which acquisitions could still be framed using the +38 yaw?
    # No selection on the helper surviving through that tick.
    lock = view(z["yaw"][sel, 78, None])
    locked = first(lock & now)
    carried = ready & (clock > 38) & (locked == clock) & (first(branch) > clock) & (first(drift) > clock)
    z["viewtime"] = whole(np.where(ready, clock, 999), 999)
    z["holdtime"] = whole(first(hold), 999)
    z["free"] = whole(fresh)
    z["appeared"] = whole(any_screen[:, :2].any(1))
    z["unengaged"] = whole(~any_screen[:, :4].any(1))
    z["lens"] = whole(first(now), 999)
    z["sight"] = dict(
        view=whole(ready),
        quick=whole(ready & (clock <= 40)),
        carry=whole(carried),
        carry_hit=whole(carried & after),
        carry_trade=whole(carried & after & z["trade"][sel]),
        held=whole(fresh & (first(hold) < 999)),
        drifted=whole(fresh & (first(full) < 999)),
        reset=whole(fresh & (first(branch) < 999)),
        coast=whole(fresh & (first(drift) < 999)),
        opened=whole(gain),
        distinct=whole(unique),
        after=whole(ready & after),
        returning=whole(gain & after),
        paid=whole(gain & after & z["trade"][sel]),
    )
    print("views", len(sel), fresh.sum(), {k: int(v.sum()) for k, v in z["sight"].items()}, flush=True)


def outcomes(z):
    first = intervals(z, 1, 16)
    last = intervals(z, 17, 38)
    delta = last - first
    pre = intervals(z, -22, -1) - intervals(z, -38, -23)
    impulse = intervals(z, 24, 32) - intervals(z, 15, 23)
    placebo = intervals(z, -8, 0) - intervals(z, -17, -9)
    early = intervals(z, 1, 16) - z["pre"]
    z["measure"] = dict(
        change=delta,
        pre=pre,
        impulse=impulse,
        placebo=placebo,
        first=first,
        last=last,
        base=z["pre"],
        immediate=early,
        raw=intervals(z, 17, 38, key="delta") - intervals(z, 1, 16, key="delta"),
    )
    with np.load(FILE) as f:
        live = np.logical_and.accumulate(f["pos"][:, 41:79, 3] > 0, axis=1)
    angle = wrap(z["yaw"][:, 41:79] - z["ref"][:, None])
    clean = (abs(angle[:, :16]) <= 5).all(1) & live[:, :16].all(1)
    sharp = (abs(angle[:, 16:]) >= 25) & live[:, 16:] & clean[:, None]
    start = np.where(sharp, np.arange(17, 39), 999).min(1)
    onset = np.sign(angle[np.arange(len(first)), 16 + sharp.argmax(1)]) * (start < 999)
    z["start"] = start
    z["phase"] = onset
    z["dir"] = np.sign(delta) * (abs(delta) > 0.5)
    z["delta"] = delta
    z["tail"] = z["dir"] * z["sign"]
    z["measure"].update(direction=z["dir"], start=onset)
    m = z["sub"]["initial"]
    z["sub"].update(
        rolling=m & (abs(z["last"]) > 0.5),
        following=m & (z["last"] * z["sign"] > 0.5),
        against=m & (z["last"] * z["sign"] < -0.5),
        unlit=m & z["free"],
    )
    print(
        "start and large change",
        [
            (key, [(q[m] == i).sum() for i in [-1, 0, 1]])
            for key, q in [("change", z["tail"]), ("start", z["phase"] * z["sign"])]
        ],
        flush=True,
    )
    # The rate change and flag threshold use a world-coordinate sign,
    # with no gun sector in the labels used for fitting.
    return dict(
        change=delta,
        impulse=impulse,
        last=last,
        absolute=abs(delta),
        direction=z["dir"],
        start=onset,
        view=z["sight"]["view"],
        opened=z["sight"]["opened"],
        carry=z["sight"]["carry"],
        hit=z["hit"] < 999,
        trade=z["trade"],
    )


def design(pack):
    z, t, c, motion, screen, h = pack
    x = designs(*pack)
    v = z["speed"][:, :40]
    past = []
    for length in (1, 2, 4, 8, 16, 24, 32):
        hist = v[:, -length:]
        d = hist.mean(1)
        past.extend([d / 3, np.tanh(2 * d), abs(d) / 3, np.abs(hist).mean(1) / 3, hist.std(1) / 3])
    dv = np.diff(v, axis=1)
    hist = np.column_stack([*past, v[:, -1] / 5, dv[:, -4:] / 5, (z["last"] - z["pre"]) / 3])
    base = x["unsigned"]
    momentum = np.c_[base, hist]
    p = c["p"][z["ids"]]
    rival = c["audio"][t["wrong"][z["ids"]], 1, 0]
    teammate = wrap(30 * rival.argmax(1)) * rival.any(1)
    velocity = p[:, 5, :2] - p[:, 3, :2]
    speed = np.linalg.norm(velocity, axis=1) / 30
    near = h["near"][z["ids"]]

    def term(a):
        s = np.sign(a)
        return np.c_[
            s,
            sine(a),
            s * (abs(a) <= 60),
            s * (abs(a) >= 120),
            s * near,
            s * speed,
            s * np.tanh(z["last"]),
            s * np.tanh(abs(z["last"])),
            s * np.tanh(z["pre"]),
            s * (abs(z["last"]) <= 0.2),
            sine(a) * near,
            s * h["front"][z["ids"]],
        ]

    cue = z["cue"]
    return dict(
        momentum=momentum,
        report=np.c_[momentum, term(cue)],
        prior=base,
        subject=np.c_[base, term(cue)],
        simple=np.c_[momentum, z["sign"]],
        mirror=np.c_[momentum, term(cue * z["perm"])],
        peer=np.c_[momentum, term(teammate)],
        ally=np.c_[momentum, term(z["rel"])],
        route=np.c_[momentum, term(abs(cue) * z["directions"]["flight"])],
        compact=np.c_[np.ones(len(cue)), hist, z["rel"] / 180, near, speed, abs(cue) / 180],
        minimal=np.c_[np.ones(len(cue)), hist, z["rel"] / 180, near, speed, abs(cue) / 180, term(cue)],
    )


TERNARY = {"direction", "start"}
REGRESS = {"change", "impulse", "last", "absolute"}


def fit(pack, y):
    z = pack[0]
    target = []
    for k, v in y.items():
        if k in TERNARY:
            target.extend([v > 0, v < 0])
        else:
            target.append(v)
    bank = {}
    labels = np.column_stack(target).astype(float)
    for name, f in design(pack).items():
        assert np.isfinite(f).all()
        result = ridge(f, labels, z["sub"]["initial"], z["group"], z["folds"], 95, True)
        for split, a in result.items():
            loc = 0
            out = {}
            for k in y:
                if k in TERNARY:
                    p = a[:, loc : loc + 2].clip(0, 1)
                    p /= np.maximum(1, p.sum(1, keepdims=True))
                    out[k] = np.c_[p, 1 - p.sum(1)]
                    loc += 2
                else:
                    out[k] = a[:, loc] if k in REGRESS else a[:, loc].clip(0, 1)
                    loc += 1
            bank[split, name] = out
    return bank


def score(z, y, bank, rows):
    for s in z["folds"]:
        pairs = [("report", a) for a in ("momentum", "prior", "subject", "simple", "mirror", "peer", "ally", "route")]
        pairs.extend([("momentum", "prior"), ("minimal", "compact"), ("subject", "prior")])
        for model, ref in pairs:
            for key, v in y.items():
                p = bank[s, model][key]
                q = bank[s, ref][key]
                if key in TERNARY:
                    actual = np.c_[v > 0, v < 0, v == 0]
                    loss = ((actual - p) ** 2).sum(1)
                    old = ((actual - q) ** 2).sum(1)
                else:
                    loss = (p - v) ** 2
                    old = (q - v) ** 2
                scopes = ["initial"]
                if (model, ref) == ("report", "momentum") and key in ("change", "direction", "start", "view"):
                    scopes.extend(["still", "off", "isolated", "rolling", "following", "against", "observed", "hidden"])
                if s != "strict" and ref not in ("momentum", "prior", "peer", "mirror", "compact"):
                    continue
                for scope in scopes:
                    m = z["sub"][scope]
                    gain = (old - loss)[m]
                    rows.append(
                        dict(
                            scope=scope,
                            task=key,
                            model=model,
                            ref=ref,
                            split=s,
                            n=m.sum(),
                            events=np.count_nonzero(v[m]) if key not in REGRESS else np.nan,
                            old=old[m].mean(),
                            score=loss[m].mean(),
                            gain=gain.mean(),
                            **stats(z["f"].iloc[m], gain),
                        )
                    )
    print("fits", len(rows), flush=True)


def matched(z, h, bank, rows):
    m = z["sub"]["initial"]
    ix = z["ids"]
    s = z["sign"]
    v = np.c_[
        np.clip(z["last"], -2, 2),
        np.clip(z["pre"], -2, 2),
        abs(z["cue"]) / 90,
        2 * h["near"][ix],
        sine(z["rel"]),
        sine(90 + z["rel"]),
        h["lateral"][ix],
        abs(h["lateral"][ix]),
    ]
    ab = []
    for g in np.unique(z["g"][m]):
        take = m & (z["g"] == g)
        i = np.where(take & (s > 0))[0]
        j = np.where(take & (s < 0))[0]
        if not (len(i) and len(j)):
            continue
        cost = ((v[i, None] - v[j]) ** 2).sum(2)
        p, q = np.unravel_index(cost.argmin(), cost.shape)
        ab.append((i[p], j[q]))
    a, b = np.array(ab).T
    assert len(a) == 525 and (z["g"][a] == z["g"][b]).all()
    flat = z["sub"]["still"]
    align = np.sign(z["rel"][a]) == np.sign(z["rel"][b])
    mask = dict(
        pair=np.ones(len(a), bool),
        both_still=flat[a] & flat[b],
        same_ally=align,
        equal_prior=(abs(z["last"][a] - z["last"][b]) < 0.25) & (abs(z["pre"][a] - z["pre"][b]) < 0.25),
        off_pair=z["sub"]["off"][a] & z["sub"]["off"][b],
    )

    def diff(x):
        return (x[a] - x[b]) * 0.5

    for scope, use in mask.items():
        if not use.any():
            continue
        f = z["f"].iloc[a[use]]
        for key, x in z["measure"].items():
            delta = diff(x)[use]
            rows.append(
                dict(
                    scope=scope,
                    task="net_" + key,
                    model="opposite",
                    n=len(f),
                    gain=delta.mean(),
                    events=(delta > 0).sum(),
                    away=(delta < 0).sum(),
                    **stats(f, delta),
                )
            )
        for split in z["folds"]:
            for key in ("change", "direction", "start"):
                target = diff(z["measure"][key])[use]

                def prediction(model, key=key, split=split, use=use):
                    p = bank[split, model][key]
                    if key in TERNARY:
                        p = p[:, 0] - p[:, 1]
                    return diff(p)[use]

                estimate = prediction("report")
                prev = prediction("momentum")
                gain = (target - prev) ** 2 - (target - estimate) ** 2
                rows.append(
                    dict(
                        scope=scope,
                        task=key,
                        model="report",
                        ref="momentum",
                        split=split,
                        n=len(f),
                        old=np.mean((target - prev) ** 2),
                        score=np.mean((target - estimate) ** 2),
                        gain=gain.mean(),
                        **stats(f, gain),
                    )
                )
                if split == "strict":
                    d = target - prev
                    rows.append(
                        dict(
                            scope=scope,
                            task="residual_" + key,
                            model="momentum",
                            split=split,
                            n=len(f),
                            gain=d.mean(),
                            **stats(f, d),
                        )
                    )
    return a, b


def clinical(z, rows):
    # Post-decision conditions below are outcomes or diagnostic slices
    # only. They are never used to define a forecast cohort.
    m = z["sub"]["initial"]
    signs = z["sign"]
    start = z["phase"] * signs
    turn = z["tail"]
    sight = z["sight"]
    scopes = {
        key: z["sub"][key]
        for key in [
            "initial",
            "still",
            "off",
            "isolated",
            "rolling",
            "following",
            "against",
            "hidden",
            "observed",
            "unlit",
        ]
    }
    for label, take in scopes.items():
        for key, x in z["measure"].items():
            signed = x[take] * signs[take]
            rows.append(
                dict(
                    scope=label,
                    task="net_" + key,
                    model="gun",
                    n=take.sum(),
                    gain=signed.mean(),
                    events=(signed > 0).sum(),
                    away=(signed < 0).sum(),
                    **stats(z["f"].iloc[take], signed),
                )
            )
        for k in ["held", "reset", "drifted", "coast"]:
            a = sight["view"][take].astype(float)
            b = sight[k][take].astype(float)
            rows.append(
                dict(
                    scope=label,
                    task="field",
                    model="actual",
                    ref=k,
                    n=take.sum(),
                    events=a.sum(),
                    old=b.mean(),
                    score=a.mean(),
                    gain=(a - b).mean(),
                    added=(a > b).sum(),
                    lost=(b > a).sum(),
                    **stats(z["f"].iloc[take], a - b),
                )
            )
    phases = {
        "build": (turn > 0) & (z["measure"]["last"] * signs > 0),
        "ease": (turn > 0) & (z["measure"]["last"] * signs <= 0),
        "all": m,
        "accelerate": turn > 0,
        "oppose": turn < 0,
        "flat": turn == 0,
        "respond": start > 0,
        "reverse": start < 0,
        "unchanged": start == 0,
        "new": z["free"],
        "seen": z["appeared"],
        "blocked": ~z["free"],
        "respond_only": (start > 0) & z["free"],
    }
    for label in ("initial", "still", "off", "rolling"):
        for key, x in phases.items():
            q = scopes[label] & x
            if not q.any():
                continue
            rows.append(
                dict(
                    scope=label,
                    task="audit",
                    model=key,
                    n=q.sum(),
                    events=(turn[q] > 0).sum(),
                    away=(turn[q] < 0).sum(),
                    started=(start[q] > 0).sum(),
                    prior=(z["appeared"] & q).sum(),
                    shot=(z["gun"][q] <= 128).sum(),
                    hit=(z["hit"][q] <= 128).sum(),
                    trade=z["trade"][q].sum(),
                    **{k: v[q].sum() for k, v in sight.items()},
                )
            )


def calls(z, bank, rows):
    m = z["sub"]["initial"]
    for label, target in [
        ("direction", z["tail"] > 0),
        ("start", z["phase"] * z["sign"] > 0),
        ("opened", z["sight"]["opened"]),
    ]:
        for name in ("report", "momentum", "mirror"):
            p = bank["strict", name][label]
            score = np.where(z["sign"] > 0, p[:, 0], p[:, 1]) if p.ndim == 2 else p
            cuts = {"start": [0.1, 0.2, 0.3], "direction": [0.25, 0.35, 0.45], "opened": [0.05, 0.1, 0.2]}
            for cut in cuts[label]:
                ids = np.lexsort((-score, z["stamp"], z["r"]))
                ids = ids[m[ids] & (score[ids] >= cut)]
                k = ids[np.unique(z["r"][ids], return_index=True)[1]]
                if not len(k):
                    continue
                q = k[target[k]]
                lag = z["start"][q] if label == "start" else z["viewtime"][q]
                ready = len(q) and label != "direction"
                rows.append(
                    dict(
                        scope="call",
                        model=name,
                        split="strict",
                        task=label,
                        cut=cut,
                        n=len(k),
                        events=len(q),
                        expected=score[k].sum(),
                        tick=np.median(lag) if ready else np.nan,
                        hit=(z["hit"][q] <= 128).sum(),
                        trade=z["trade"][q].sum(),
                        view=z["sight"]["view"][q].sum(),
                        opened=z["sight"]["opened"][q].sum(),
                    )
                )


def later(pack, rows):
    z, t, c, motion, screen, h = pack
    with np.load(FILE) as f:
        pose = f["pos"]
    eligible = z["sub"]["initial"] & z["unengaged"] & (z["gun"] > 38) & (pose[:, 78, 3] > 0) & (z["death"] > 38)
    assert (z["hit"][eligible] > 38).all() and (z["finish"][eligible] > 38).all()
    baseline = designs(*pack)["unsigned"]
    here = pose[:, 78]
    prev = pose[:, 40]
    drift = here[:, :2] - prev[:, :2]
    step = here[:, :2] - pose[:, 70, :2]
    travel = np.linalg.norm(drift, axis=1) / 130
    direction = wrap(np.degrees(np.arctan2(drift[:, 1], drift[:, 0])) - prev[:, 2])
    spin = wrap(here[:, 2] - prev[:, 2])
    early = wrap(pose[:, 56, 2] - prev[:, 2])
    now = np.c_[
        here[:, 3] / 100,
        travel,
        np.linalg.norm(step, axis=1) / 28,
        sine(direction) * travel,
        sine(90 + direction) * travel,
        travel * travel,
    ]
    rates = np.c_[
        sine(early),
        sine(spin),
        abs(early) / 90,
        abs(spin) / 90,
        z["measure"]["first"] / 2,
        z["measure"]["last"] / 2,
        z["pre"],
        z["phase"],
        z["dir"],
        np.clip(z["delta"], -2, 2),
    ]

    def evidence(a, orientation=spin):
        d = abs(wrap(orientation - a))
        b = abs(wrap(early - a))
        close = np.exp(-d / 25)
        return np.c_[
            np.sign(a),
            sine(a),
            close,
            np.exp(-b / 25),
            d / 180,
            close * travel,
            close * h["near"][z["ids"]],
            close * (abs(orientation) >= 25),
            sine(a) * sine(orientation),
            np.sign(a) * z["phase"],
            np.sign(a) * z["dir"],
            (abs(a) - d) / 90,
            abs(d) < 25,
            abs(d) < 45,
        ]

    minimal = np.c_[baseline, now, rates, evidence(z["rel"])]
    x = dict(
        blind=minimal,
        body=np.c_[baseline, now, np.sign(z["cue"])],
        aimed=np.c_[minimal, evidence(z["cue"])],
        mirror=np.c_[minimal, evidence(z["cue"] * z["perm"])],
        peer=np.c_[minimal, evidence(abs(z["cue"]) * z["directions"]["peer"])],
        stale=np.c_[minimal, evidence(z["cue"], early)],
        side=np.c_[minimal, np.sign(z["cue"])],
    )
    target = dict(
        view=z["lens"] <= 128, hit=z["hit"] <= 128, trade=z["trade"], far=(z["hit"] >= 102) & (z["hit"] <= 128)
    )
    labels = np.column_stack(list(target.values())).astype(float)
    pred = {k: ridge(v, labels, eligible, z["group"], z["folds"], 95, True) for k, v in x.items()}
    for split in z["folds"]:
        for ref in ("body", "blind", "mirror", "peer", "side", "stale"):
            for j, (task, y) in enumerate(target.items()):
                p = pred["aimed"][split][:, j].clip(0, 1)
                q = pred[ref][split][:, j].clip(0, 1)
                delta = ((q - y) ** 2 - (p - y) ** 2)[eligible]
                rows.append(
                    dict(
                        scope="update",
                        task=task,
                        split=split,
                        model="aimed",
                        ref=ref,
                        n=eligible.sum(),
                        events=y[eligible].sum(),
                        expected=p[eligible].sum(),
                        old=((q - y) ** 2)[eligible].mean(),
                        score=((p - y) ** 2)[eligible].mean(),
                        gain=delta.mean(),
                        **stats(z["f"].iloc[eligible], delta),
                    )
                )
    for model in ("aimed", "blind", "stale"):
        for j, (task, y) in enumerate(target.items()):
            if task not in ("hit", "trade"):
                continue
            p = pred[model]["strict"][:, j].clip(0, 1)
            for cut in [0.1, 0.15, 0.2] if task == "hit" else [0.05, 0.1]:
                order = np.lexsort((-p, z["stamp"], z["r"]))
                order = order[eligible[order] & (p[order] >= cut)]
                a = order[np.unique(z["r"][order], return_index=True)[1]]
                if not len(a):
                    continue
                right = a[y[a]]
                lag = z["hit" if task == "hit" else "finish"][right] - 38
                assert ((lag > 0) & (lag <= 90)).all()
                rows.append(
                    dict(
                        scope="follow",
                        task=task,
                        split="strict",
                        model=model,
                        n=len(a),
                        cut=cut,
                        events=len(right),
                        expected=p[a].sum(),
                        hit=(z["hit"][a] <= 128).sum(),
                        trade=z["trade"][a].sum(),
                        tick=np.median(lag) if len(lag) else np.nan,
                        long=(lag >= 64).sum(),
                    )
                )
    return eligible, pred["aimed"]["strict"][:, 1].clip(0, 1)


def examples(z, bank, ids, live, p):
    s = z["sign"]

    def estimate(model):
        a = bank["strict", model]["start"]
        return np.where(s > 0, a[:, 0], a[:, 1])

    actual = estimate("report")
    old = estimate("momentum")
    sig = z["sight"]
    start = z["phase"] * s
    pair = np.zeros(len(s), bool)
    pair[np.concatenate(ids)] = True
    for name, m in [
        ("new", sig["carry_trade"] & (start > 0)),
        ("fresh", sig["carry_hit"] & (start > 0)),
        ("paid", sig["paid"] & pair),
        ("update", z["trade"] & live & (start > 0)),
        ("miss", live & (start > 0) & (z["hit"] > 128)),
        ("absent", start == 0),
    ]:
        candidates = np.flatnonzero(m & z["sub"]["initial"])
        if not len(candidates):
            continue
        k = candidates[np.argmax((actual - old + 0.5 * p * live)[candidates])]
        row = z["f"].iloc[k]
        print(
            name,
            row.demo,
            row["round"],
            z["r"][k],
            z["stamp"][k],
            "helper victim shooter",
            slot(z["actor"][k]),
            slot(z["ally"][k]),
            slot(z["attacker"][k]),
            "yaw sector ally",
            np.round([z["ref"][k], z["cue"][k], z["rel"][k]], 1),
            "p start +38hit",
            np.round([old[k], actual[k], p[k] if live[k] else -1], 4),
            "first last acc",
            np.round([z["measure"][q][k] for q in ("first", "last", "change")], 3),
            "start view held shot hit kill allyloss died",
            *[int(z[q][k]) for q in ("start", "viewtime", "holdtime", "gun", "hit", "finish", "fell", "death")],
            "yaw+16,38",
            np.round(z["yaw"][k, [56, 78]], 1),
            flush=True,
        )


def main():
    pack = setup()
    z = pack[0]
    z.update(last=intervals(z, -7, 0), pre=intervals(z, -15, 0))
    sights(z)
    y = outcomes(z)
    bank = fit(pack, y)
    rows = []
    score(z, y, bank, rows)
    ids = matched(z, pack[-1], bank, rows)
    clinical(z, rows)
    calls(z, bank, rows)
    live, p = later(pack, rows)
    examples(z, bank, ids, live, p)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "nephritecue.csv", index=False, float_format="%.10g")
    q = df.query("scope=='initial' and model=='report' and ref=='momentum' and split=='strict'")
    print(q[["task", "events", "old", "score", "gain", "series_low", "series_high"]].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
