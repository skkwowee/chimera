"""Enstatite. Who kills the responder, and was there crossfire?

Offline development only. Hedenbergite landmarks at +32, +40 and +48
from the first four-tick sample on or after teammate death. A previously
quiet responder without a recent sampled screen is near a shooting ally
who falls within 32 ticks of impact to the only rival estimated on that
ally's screen. Keep the earliest impact per fallen teammate and responder.
At a landmark the round is open, both responder and rival are alive and
no sampled same-rival screen has yet appeared for that responder.
All cohorts and tactical diagnoses use spectator information. No advice,
perception, communication, target identification or causal effect implied.

Death is responder loss by ally death +96 or earlier round end.
Unpaid is Death with no post-landmark gun damage by the responder
to that specific rival through that horizon. It does not exclude hits on
others. Untouched requires no opposing player hit by the responder.
Same and Other classify Unpaid by actual gun killer. Other losses stay
separate. Fatal-source diagnostics concern only Same and Other. Win is
per responder. Group residuals subtract the held gun-free win forecast
from actual outcomes. Cases overlap, diagnoses condition on later events.

Reconstruct all opposing directed screens every four ticks from +16.
Require living participants, camera and scope, static head or chest
ray, smoke-clear chest ray and no viewer flash. Strong requires both
rays clear of smoke and walls. A future threat means at least one rival
with a screen on the responder after the landmark to the same cutoff.
Flank requires a rival other than the fallen shooter's killer. Blind
requires an incoming screen without a simultaneous return screen.
Double means two incoming screens at the same sample. Cross further
requires their bearings from responder to differ at least 45 degrees.
Solo is an incoming screen with neither a reciprocal responder screen
nor any other teammate with a screen of its source at that sample.
Fatal flags concern the actual gun killer specifically before death.
Unseen means no post-reading responder screen of the killer. Samples
can miss a fight that unfolds between frames. These are retrospective
estimates only and do not enter any forecast features.

Primary is whether anonymous sector dispersion and responsive turning
improve Unpaid Brier over Hedenbergite Full at +48. Empty has friendly
movement, status, activity, public counts and shared cover projections.
Head adds signed turns and friendly alignment. Full adds anonymous
gunfire, range 2,000 units, suppressing any bin with a nearby firing
teammate. Quantize each shot relative to listener yaw at emission,
30 degree sectors, then combine per eight ticks from +9. Use poses
interpolated between samples through the reading only. Span adds
angular spread, number of active bins, latest offset, movement toward
or away and signed turn into the sector. Rotated turns bearings 90
degrees for these extra features. Stale shifts the report window and
responder pose eight ticks earlier. Wound uses only own recent HP
change and damage timing. Peer uses friendly firing and damage only.
Combined adds all three blocks to Full. No attacker, enemy pose or
incoming hostile screen as a feature.

After identifying other gun killers as the main loss pathway, test
a single anonymous potential contact flag from the responder's own
camera reconstruction at the landmark. Look adds that bit to Empty,
Four and Eight substitute earlier snapshots, Both requires consecutive
screens, Clear requires strong sight, Mate uses the nearest living
teammate's screen instead. Full_look adds the bit to Full. A second
parsimonious model, Only, estimates separate training rates by this
flag alone, adding five pseudo-observations at the overall training
mean in each stratum. No source, count, position or incoming exposure
is offered to these models. Screen flags indicate possible information,
not verified observations. Same-rival sight exclusion makes any such
current screen necessarily a different enemy in these selected cases.
All contact comparisons are exploratory and offline.

Fit each landmark separately with Tantalite ridge logistic 300 and
training standardization. Win_mix trains on the Empty features and
Unpaid, averaging the two possible branches at test time under the
predicted risk only. Strict excludes both teams, event and map.
Teams permits map. Maps excludes map alone. First keeps all responders
at the first eligible death per round. Positive score gain is reference
minus model Brier. Intervals use 5,000 series draws at fixed predictions.
Calls use first threshold crossing per round, highest score on ties.
Median lead in seconds on hits. Examples use one-based team slots,
absolute impact tick and relative ticks at 64 Hz. Exploratory throughout.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from goethiteview16 import TriangleMesh, clear, clouds, eye, frame, obscured, rtcore_scene
from hedenbergiteview16 import (
    OUT,
    angle,
    bootstrap,
    build,
    emissions,
    first,
    folds,
    groups,
    history,
    load,
    logits,
    norm,
    pose,
    prepare,
    read,
    scale,
    window,
    wrap,
)
from scipy.special import expit

FILE = OUT / "enstatiteview.csv"
AGES = np.arange(16, 97, 4)
KEYS = ("unpaid", "death", "untouched", "same", "other", "threat", "flank", "blind", "double", "cross", "solo", "win")


def spectator(d, t, bank, z, fall):
    """Reconstruct regular sampled lines for labels, including potential teammate support."""
    n = len(t["r"])
    row, h = np.where(
        (t["clock"][:, None] + AGES) <= np.minimum.reduce([t["remaining"], t["loss"] - 1, t["death"] + 96])[:, None]
    )
    lag = t["clock"][row] + AGES[h]
    offset = bank["off"].searchsorted(lag)
    np.testing.assert_array_equal(bank["off"][offset], lag)
    pos = bank["x"][row, offset]
    r = t["r"][row]
    live = fall[r] > (t["tick"][row] + lag)[:, None]
    opposite = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    allowed = np.zeros((len(row), 10, 10), bool)
    for start in range(0, len(row), 3000):
        ix = slice(start, start + 3000)
        a = pos[ix]
        allowed[ix] = frame(a, a[:, :, 10] > 0)[1]
    allowed &= live[:, :, None] & live[:, None, :] & opposite[None] & (pos[:, :, 14, None] <= 0)
    f = d.iloc[r].reset_index(drop=True)
    f["seconds"] = z["sec"][t["u"][row]] + lag / 64
    smoke = clouds(f)
    clear_view = np.zeros_like(allowed)
    strong = np.zeros_like(allowed)
    for name, idx in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, i, j = np.where(allowed[idx])
        k = idx[q]
        start = eye(pos[k, i])
        head = eye(pos[k, j])
        body = pos[k, j, :3].copy()
        body[:, 2] += 45 - 14 * pos[k, j, 11]
        a = clear(scene, start, head)
        b = clear(scene, start, body)
        visible = (a | b) & ~obscured(smoke, k, start, body)
        clear_view[k, i, j] = visible
        strong[k, i, j] = visible & a & b & ~obscured(smoke, k, start, head)
        del mesh, tri, scene
    slot = t["i"][row]
    ix = np.arange(len(row))
    support = clear_view.copy()
    support[ix, slot] = False
    dist = norm(pos[:, :, :3] - pos[ix, slot, None, :3])
    dist[(np.arange(10)[None, :] // 5 != slot[:, None] // 5) | ~live | (pos[:, :, 5] <= 0)] = np.inf
    dist[ix, slot] = np.inf
    mate_flag = clear_view[ix, dist.argmin(1)].any(1) & np.isfinite(dist.min(1))
    source = angle(pos[:, :, :2] - pos[ix, slot, None, :2])
    wide = abs(wrap(source[:, :, None] - source[:, None, :])) >= 45
    out = {}

    def put(name, array):
        a = np.zeros((n, len(AGES), *array.shape[1:]), bool)
        a[row, h] = array
        out[name] = a

    incoming = clear_view[ix, :, slot]
    reverse = clear_view[ix, slot, :]
    backup = support.any(1)
    put("incoming", incoming)
    put("outgoing", reverse)
    put("self_contact", reverse.any(1))
    put("self_clear", strong[ix, slot, :].any(1))
    put("mate_contact", mate_flag)
    put("backup", backup)
    put("double", incoming.sum(1) >= 2)
    for name, v in (("cross", incoming), ("strong", strong[ix, :, slot])):
        put(name, (wide & v[:, :, None] & v[:, None, :]).any((1, 2)))
    print("spectator", len(row), "snapshots", int(allowed.sum()), "rays", int(clear_view.sum()), "screens", flush=True)
    return out


def match(t):
    return (10 * t["r"] + t["j"]) * 10 + t["i"]


def targets(t, y, raw, screens, age):
    n = len(t["r"])
    a, e = window(raw, t["r"], t["tick"], 128)
    _, tick, src, dst, gun, kind, hp = e.T
    lag = tick - t["tick"][a]
    i = t["i"][a]
    post = (lag > t["when"][a]) & (lag <= t["death"][a] + 96)
    hostile = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    shot = post & hostile & (gun == 1)
    dead = shot & (kind == 1) & (dst == i)
    np.testing.assert_array_equal(lag[dead], t["loss"][a[dead]])
    attacker = np.full(n, -1)
    attacker[a[dead]] = src[dead]

    def any_event(flag):
        return np.bincount(a[flag], minlength=n) > 0

    dealt = shot & (kind == 0) & (src == i) & (hp > 0)
    np.testing.assert_array_equal(y["hit"], any_event(dealt & (dst == t["opponent"][a])))
    death = ~y["survive"]
    unpaid = death & ~y["hit"]
    same = unpaid & (attacker == t["opponent"])
    other = unpaid & (attacker >= 0) & ~same
    untouched = death & ~any_event(dealt)
    assert not (untouched & ~unpaid).any()
    incoming = screens["incoming"]
    outgoing = screens["outgoing"]
    backup = screens["backup"]
    future = age < AGES
    check = outgoing[np.arange(n), :, t["opponent"]]
    np.testing.assert_array_equal((check & future & (age + 32 >= AGES)).any(1), y["line"])
    rival = np.arange(10)[None, :] == t["opponent"][:, None]
    target = (np.arange(10)[None, :] == attacker[:, None]) & unpaid[:, None]

    def later(v):
        return v[:, future].reshape(n, -1).any(1)

    def fatal(v):
        return later(v & target[:, None, :])

    can_see = incoming & target[:, None, :]
    fatal_at = np.where(can_see.any(2) & future, AGES, 999).min(1)
    fatal_shot = post & (src == attacker[a]) & (kind == 2) & (gun == 1) & (lag <= t["loss"][a])
    actual_shot = np.full(n, 999)
    np.minimum.at(actual_shot, a[fatal_shot], lag[fatal_shot])
    t.update(
        fatal_in=fatal(incoming),
        fatal_out=fatal(outgoing),
        fatal_backup=fatal(incoming & backup),
        fatal_solo=fatal(incoming & ~outgoing & ~backup),
        fatal_now=can_see[:, age == AGES].any((1, 2)),
        fatal_at=np.where(fatal_at < 999, t["clock"] + fatal_at, 999),
        shooter_fire=actual_shot,
        threat_now=incoming[:, age == AGES].any((1, 2)),
        other_now=(incoming[:, age == AGES] & ~rival[:, None, :]).any((1, 2)),
    )
    y.update(
        unpaid=unpaid,
        death=death,
        untouched=untouched,
        same=same,
        other=other,
        threat=later(incoming),
        flank=later(incoming & ~rival[:, None, :]),
        blind=later(incoming & ~outgoing),
        double=later(screens["double"]),
        cross=later(screens["cross"]),
        strong=later(screens["strong"]),
        solo=later(incoming & ~outgoing & ~backup),
    )
    return np.column_stack([y[k] for k in KEYS]).astype(float)


def features(t, y, x, bank, raw, guns, age, contact):
    models, _ = build(t, y, x, bank, guns, age)
    at = t["when"]
    actor = t["i"]
    n = len(at)

    def summary(offset, delta):
        earlier = dict(t, when=at - offset)
        on, az, *_ = emissions(bank, earlier, guns, age - offset)
        # Current uses +9 onward. Stale uses +1 onward, the same duration.
        if offset == 0:
            on = on[:, :-1]
            az = az[:, :-1]
        now = pose(bank, t, at - offset, actor)
        past = pose(bank, t, at - offset - 12, actor)
        az = az + delta
        sep = np.where(on[:, :, None] & on[:, None, :], abs(wrap(az[:, :, None] - az[:, None, :])), 0).max((1, 2))
        active = on.any(1)
        last = az[np.arange(n), on.argmax(1)]
        dif = wrap(last - now[:, 3])
        old = wrap(last - past[:, 3])
        move = now[:, :2] - past[:, :2]
        arc = np.deg2rad(last - angle(move))
        turn = wrap(now[:, 3] - past[:, 3])
        return np.c_[
            active,
            on.sum(1),
            sep / 90,
            sep >= 60,
            active * np.cos(np.deg2rad(dif)),
            active * np.sin(np.deg2rad(dif)),
            active * (abs(old) - abs(dif)).clip(-60, 60),
            active * norm(move) * np.cos(arc),
            active * norm(move) * abs(np.sin(arc)),
            active * (np.sign(old) * turn).clip(-60, 60),
        ]

    span = summary(0, 0)
    stale = summary(8, 0)
    rotate = summary(0, 90)
    a, e = window(raw, t["r"], t["tick"], age + 32)
    _, tick, src, dst, gun, kind, hp = e.T
    lag = t["tick"][a] + at[a] - tick
    prev = lag >= 0
    i = actor[a]
    hurt = prev & (kind == 0) & (hp > 0)
    own = hurt & (dst == i)
    peer = hurt & (dst >= 0) & (dst // 5 == i // 5) & (dst != i) & (dst != t["j"][a])
    firing = prev & (kind == 2) & (gun == 1) & (src >= 0) & (src // 5 == i // 5) & (src != i) & (src != t["j"][a])

    def pulse(flag):
        delay = np.full(n, 999)
        np.minimum.at(delay, a[flag], lag[flag])
        return np.c_[delay <= 8, delay <= 16, delay <= 32, delay < 999]

    def total(flag, weights):
        return np.bincount(a[flag], weights[flag], minlength=n)

    wound = np.c_[pulse(own), total(own, hp), total(own & (lag <= 16), hp)]
    peer_info = np.c_[pulse(peer), pulse(firing), total(peer, hp)]
    t.update(
        hurt=wound[:, 3].astype(bool),
        separate=span[:, 3].astype(bool),
        turn_in=span[:, 6] > 5,
        turn_out=span[:, 6] < -5,
    )
    full = models["full"]
    now = contact["self_contact"][:, -1]
    four = contact["self_contact"][:, -2]
    eight = contact["self_contact"][:, -3]
    clear_now = contact["self_clear"][:, -1]
    mate = contact["mate_contact"][:, -1]
    both = now & four
    t.update(look=now, four=four, eight=eight, mate=mate, both=both, clear_now=clear_now)

    def add(flag):
        return np.c_[models["empty"], flag]

    return dict(
        look=add(now),
        four=add(four),
        eight=add(eight),
        both=add(both),
        clear=add(clear_now),
        mate=add(mate),
        full_look=np.c_[full, now],
        empty=models["empty"],
        head=models["head"],
        full=full,
        emit=models["emit"],
        span=np.c_[full, span],
        stale=np.c_[full, stale],
        rotated=np.c_[full, rotate],
        wound=np.c_[full, wound],
        peer=np.c_[full, peer_info],
        combined=np.c_[full, span, wound, peer_info],
    )


def fit(d, t, x, truth, cv, group):
    p = {k: np.full_like(truth, np.nan) for k in x}
    p["only"] = np.full_like(truth, np.nan)
    mix = {k: np.full(len(truth), np.nan) for k in ("empty", "full", "span", "combined", "look", "only")}
    for a, b in cv:
        tr, te = a[group], b[group]
        assert not (tr & te).any() and np.isnan(p["empty"][te]).all()
        for name, matrix in x.items():
            v, z = scale(matrix, tr, te)
            p[name][te] = expit(z @ logits(v, truth[tr], steps=22))
        for val in (True, False):
            selected = t["look"] == val
            prior = truth[tr].mean(0)
            p["only"][te & selected] = (truth[tr & selected].sum(0) + 5 * prior) / ((tr & selected).sum() + 5)
        v, z = scale(x["empty"], tr, te)
        beta = logits(np.c_[v, 5 * truth[tr, 0]], truth[tr, -1, None], steps=22)
        branch = expit(z @ beta[:-1] + np.array([[0, 5]]) * beta[-1])
        for key in mix:
            mix[key][te] = branch[:, 0] + p[key][te, 0] * (branch[:, 1] - branch[:, 0])
    assert all(np.isfinite(a).all() for a in (*p.values(), *mix.values()))
    return p, mix


def describe(d, t, y, p, age, rows):
    facets = groups(t)
    scopes = dict(
        all=facets["all"],
        first=facets["first"],
        quiet=facets["quiet"],
        unpaid=y["unpaid"],
        untouched=y["untouched"],
        same=y["same"],
        other=y["other"],
        unclassified=y["unpaid"] & ~(y["same"] | y["other"]),
        other_untouched=y["other"] & y["untouched"],
        same_untouched=y["same"] & y["untouched"],
        any_damage=y["unpaid"] & ~y["untouched"],
        threat=y["threat"],
        blind=y["blind"],
        double=y["double"],
        cross=y["cross"],
        strong=y["strong"],
        solo=y["solo"],
        flank=y["flank"],
        first_other=facets["first"] & y["other"],
        threat_now=t["threat_now"],
        other_now=t["other_now"],
        hurt=t["hurt"],
        unhurt=~t["hurt"],
        separate=t["separate"],
        turn_in=t["turn_in"],
        turn_out=t["turn_out"],
        active=t["reported"],
    )
    scopes.update(
        look=t["look"],
        no_look=~t["look"],
        held=t["both"],
        new=t["look"] & ~t["four"],
        clear=t["clear_now"],
        earlier=t["eight"],
        look_unhurt=t["look"] & ~t["hurt"],
        other_screen=y["other"] & t["look"],
        other_outside=y["other"] & ~t["look"],
    )
    for name, m in scopes.items():
        if not m.any():
            continue
        residual = y["win"][m] - p["empty"][m, -1]
        ci = bootstrap(d, t["r"][m])(residual) if m.sum() >= 15 else dict(gain=residual.mean())
        at = t["fatal_at"][m]
        valid = at < 999
        lead = (t["loss"][m][valid] - at[valid]) / 64
        rows.append(
            dict(
                kind="group",
                age=age,
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(t["r"][m])),
                **{k: int(y[k][m].sum()) for k in KEYS + ("strong", "hit", "line", "fire", "trade")},
                **{
                    k: int(t[k][m].sum())
                    for k in (
                        "fatal_in",
                        "fatal_out",
                        "fatal_backup",
                        "fatal_solo",
                        "fatal_now",
                        "look",
                        "hurt",
                        "threat_now",
                        "other_now",
                        "separate",
                        "turn_in",
                        "turn_out",
                    )
                },
                lead=np.median(lead) if len(lead) else np.nan,
                pred=p["empty"][m, -1].mean(),
                observed=y["win"][m].mean(),
                **ci,
            )
        )
    return scopes


def scores(d, t, y, truth, p, mix, split, age, rows):
    losses = {key: (q - truth) ** 2 for key, q in p.items()}
    print(age, split, "unpaid", {k: round(float(v[:, 0].mean()), 6) for k, v in losses.items()}, flush=True)
    facets = groups(t)
    scopes = dict(all=facets["all"], first=facets["first"], quiet=facets["quiet"], unhurt=~t["hurt"])
    if split == "strict":
        describe(d, t, y, p, age, rows)
        calls(d, t, y, p, age, rows)
    for scope, m in scopes.items():
        if split != "strict" and scope != "all":
            continue
        meta = dict(age=age, split=split, scope=scope, n=m.sum(), rounds=len(np.unique(t["r"][m])))
        ci = bootstrap(d, t["r"][m])
        for model, ref in (
            ("span", "full"),
            ("span", "stale"),
            ("span", "rotated"),
            ("full", "head"),
            ("full", "empty"),
            ("emit", "empty"),
            ("wound", "full"),
            ("peer", "full"),
            ("combined", "full"),
            ("combined", "wound"),
            ("combined", "empty"),
            ("look", "empty"),
            ("look", "four"),
            ("look", "eight"),
            ("look", "mate"),
            ("look", "clear"),
            ("look", "both"),
            ("full_look", "full"),
            ("only", "empty"),
            ("only", "look"),
        ):
            if scope != "all" and (model, ref) not in (
                ("span", "full"),
                ("combined", "empty"),
                ("look", "empty"),
                ("only", "empty"),
            ):
                continue
            for j, key in enumerate(KEYS):
                if scope != "all" and key not in ("unpaid", "threat", "flank", "solo", "win"):
                    continue
                base = losses[ref][m, j]
                loss = losses[model][m, j]
                rows.append(
                    dict(
                        kind="score",
                        **meta,
                        model=model,
                        ref=ref,
                        target=key,
                        score=loss.mean(),
                        base=base.mean(),
                        observed=truth[m, j].mean(),
                        pred=p[model][m, j].mean(),
                        **ci(base - loss),
                    )
                )
        for model, v in mix.items():
            base = losses["empty"][m, -1]
            loss = (v[m] - truth[m, -1]) ** 2
            rows.append(
                dict(
                    kind="win_mix",
                    **meta,
                    model=model,
                    ref="empty",
                    target="win",
                    score=loss.mean(),
                    base=base.mean(),
                    observed=truth[m, -1].mean(),
                    pred=v[m].mean(),
                    **ci(base - loss),
                )
            )


def calls(d, t, y, p, age, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for model in ("empty", "full", "span", "combined", "look", "only"):
        q = p[model][:, 0]
        for cut in (0.05, 0.075, 0.1, 0.15):
            idx = first(r, clock, q, q >= cut)
            if not len(idx):
                continue
            hit = idx[y["unpaid"][idx]]
            lag = (t["loss"][hit] - t["when"][hit]) / 64
            rows.append(
                dict(
                    kind="call",
                    split="strict",
                    age=age,
                    model=model,
                    target="unpaid",
                    n=len(idx),
                    cut=cut,
                    rounds=len(np.unique(r)),
                    pred=q[idx].mean(),
                    observed=len(hit) / len(idx),
                    hits=len(hit),
                    miss=len(idx) - len(hit),
                    lead=np.median(lag) if len(hit) else np.nan,
                    **{goal: y[goal][idx].sum() for goal in ("same", "other", "win", "threat", "cross", "solo")},
                )
            )
    if age != 48:
        return
    q = p["look"][:, 0]
    for label, selection in dict(
        same=y["same"],
        other=y["other"],
        other_solo=y["other"] & t["fatal_solo"],
        cross=y["unpaid"] & y["cross"],
        miss=~y["unpaid"],
    ).items():
        ids = np.flatnonzero(selection)
        if not len(ids):
            continue
        a = ids[np.argmax(q[ids])]
        ex = d.iloc[r[a]]
        print(
            "example",
            label,
            ex.pair,
            ex["map"],
            ex["round"],
            int(t["tick"][a]),
            "CT" if t["side"][a] else "T",
            t["j"][a] % 5 + 1,
            t["i"][a] % 5 + 1,
            {k: round(float(p[k][a, 0]), 4) for k in ("empty", "full", "span", "combined", "look", "only")},
            {
                k: int(t[k][a])
                for k in (
                    "death",
                    "when",
                    "loss",
                    "shooter_fire",
                    "fatal_at",
                    "fatal_out",
                    "fatal_backup",
                    "separate",
                    "hurt",
                    "change",
                    "look",
                )
            },
            {k: int(y[k][a]) for k in KEYS},
            flush=True,
        )


def main():
    d, panels = prepare()
    _, _, _, raw, fall = load()
    guns = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    z = read()
    rows = []
    initial = panels[32][0]
    key = match(initial)
    order = np.argsort(key)
    assert len(key) == len(np.unique(key))
    screens = spectator(d, initial, history(initial, z), z, fall)
    for age, (t, y, x) in panels.items():
        ids = order[np.searchsorted(key[order], match(t))]
        np.testing.assert_array_equal(key[ids], match(t))
        np.testing.assert_array_equal(initial["tick"][ids], t["tick"])
        # Only outgoing anonymous contact snapshots through this landmark.
        contact = {k: screens[k][ids][:, age >= AGES] for k in ("self_contact", "self_clear", "mate_contact")}
        matrices = features(t, y, x, history(t, z), raw, guns, age, contact)
        truth = targets(t, y, raw, {k: v[ids] for k, v in screens.items()}, age)
        group, plan = folds(d, t["r"])
        for split, cv in plan.items():
            if age != 48 and split != "strict":
                continue
            p, mix = fit(d, t, matrices, truth, cv, group)
            scores(d, t, y, truth, p, mix, split, age, rows)
    pd.DataFrame(rows).to_csv(FILE, index=False, float_format="%.9f")
    print(FILE, flush=True)


if __name__ == "__main__":
    main()
