"""Peony. Who threatens the trader in the next two seconds?

Development only, using active game ticks through round end. A trade is
an opposing gun kill where the victim killed an opponent by gun in the
preceding 1..128 ticks. Use the latest such prior kill, tie by lower
victim slot. One anchor per trader, round and tick. The horizon starts
at this observed trade, not at its earlier cause, and ends at +128 or
the round end. No selection for earlier quiet, future contacts or future
survival. The primary endpoint is another opposing gun kill of the trader.
Non-gun deaths, earlier round ends and lack of contact are misses.

At the trade, score the whole cohort, assigning zero future risk to
resolved rounds or traders without live opponents. Read again at +16
and +32. Compare forecasts at each landmark on identical remaining
risk sets with a common endpoint. Stale is refit on that risk set with
only trade-time observations. Accounting rows retain every anchor and
describe already resolved and still at risk. Do not compare scores on
different survivors as evidence for a change. Delayed requires strictly
more than one second of additional lead, with earlier losses as misses.
Incoming is a secondary first opposing gun hit, conditional only on no
such hit since trade through the read. Subsequent allied follow-up is
a descriptive outcome. No post-trade reaction is required at selection.

Primary strict Brier at the observed trade compares Joint with Static.
Both know current health, equipment, orientation, visibility, smoke,
stance, readiness and displacement, last 32 ticks of cues, the previously
observed kill's geometry and elapsed time, trade-time nav possibilities
and current exposure to multiple opponents plus ally support. Joint
adds simultaneous wall-clipped extrapolation from the preceding 16
ticks for four quarter-second steps. Probe actor head and torso with
static stance, aim and smoke. Reverse negates velocity. Solo moves
only the trader. Threat removes projected allied coverage. Rotate
assigns that coverage to another living opponent where possible.
No_history omits prior kill context while retaining ordinary recent cues.
No_nav removes nav opportunity. At updates, Fresh adds historical
movement and cue changes since the trade to Joint. Stale refits the
trade-time Joint on identical active clocks with identical labels.

Horizon counts exposures cut short by ending +128 after the previous
kill instead of +128 after the trade. Its gain is a change in incidence.
Chain is an exploratory competing breakdown. Estimate a future gun hit
from the read, then conversion to gun loss conditional on being hit,
then optionally a delayed loss conditional on any such death. Integrate
at prediction time. Constant replaces the last head of each breakdown
with its training proportion. Follow requires the trader to take a hit
and a living teammate subsequently to damage that attacker's slot by
+128, possibly after the trader's death. First attackers tie to the
lower slot. Observed fixes the true first attacker for diagnosis.
Same_support requires joint projected exposure to the actual attacker
and a teammate's projected line on that opponent at the same step.
Same_none and Same_missing lack that support or that projected exposure
respectively. Follow forecasts use no actual attacker or hit information.

Read 'line' as a geometric proxy, not perception, a legal movement
or intention. Crossfire means simultaneous projected lines from two
opponents separated by at least 30 degrees around the trader. Support
means a live teammate has a projected line on an exposed opponent.
Observed attacks use positive firearm HP damage. The two-second
window may include multiple firefights. Rows can overlap by round.
Ridge logistic (80), scaling on each training fold only. Strict excludes
event, map and teams. Other refit panels overlap. Gain means reduced
Brier versus Ref, with intervals resampling series at fixed forecasts. Calls take
the first crossing per round and target, higher score then lower trader
slot to break ties. Lead in seconds on hits. All other tests exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from dahliacue16 import OUT, samples
from dahliagrid16 import grid
from gentiancue16 import frames
from magnoliacue16 import aim, dot, unit
from quincecue16 import logistic, normalize
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

AGES = (0, 16, 32)
SLOT = np.arange(10)


def trades(z):
    kills = z["kills"]
    order = np.lexsort((kills[:, 3], kills[:, 2], kills[:, 1], kills[:, 0]))
    prior = {}
    targets = {}
    for k in order:
        r, t, b, a = kills[k]
        old = prior.get((r, a))
        if old is not None and 0 < t - kills[old, 1] <= 128:
            targets.setdefault((r, t, b), (k, old))
        seen = prior.get((r, b))
        if seen is None or kills[seen, 1] < t:
            prior[r, b] = k
    h, old = np.array(list(targets.values())).T
    r, t, b, a = kills[h].T
    delta = t - kills[old, 1]
    assert np.all((delta >= 1) & (delta <= 128) & (kills[old, 2] == a) & (r == kills[old, 0]))
    df = z["frame"].iloc[h].reset_index(drop=True).assign(seconds=z["seconds"][h])
    return dict(h=h, old=old, r=r, tick=t, b=b, a=a, delay=delta, frame=df)


def outcomes(z, t):
    n = len(t["h"])
    r = t["r"]
    ev = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    size = hi - lo
    k = np.repeat(np.arange(n), size)
    ix = np.arange(len(k)) + np.repeat(lo - size.cumsum() + size, size)
    dt = ev[ix, 1] - t["tick"][k]
    use = (dt >= -31) & (dt <= 128) & (dt <= z["remaining"][t["h"][k]])
    k, dt = k[use], dt[use]
    i, j, gun, kind, hp = ev[ix[use], 2:].T
    opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
    hit = opp & (kind == 0) & (hp > 0)
    kill = opp & (kind == 1)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    step = (kind == 3) & (i >= 0)
    b = t["b"][k]

    def first(mask):
        on = mask & (dt > 0)
        out = np.full(n, 999)
        np.minimum.at(out, k[on], dt[on])
        return out

    attack = first(hit & (j == b))
    future = np.column_stack([first(hit & (j == b) & (dt > age)) for age in AGES])
    loss = first(kill & (j == b))
    other = first((kind == 1) & (j == b))
    assert np.all(attack <= loss)
    killer = np.full(n, -1)
    actual = kill & (j == b) & (dt == loss[k])
    killer[k[actual]] = i[actual]
    src = np.full(n, 10)
    by = hit & (j == b) & (dt == attack[k])
    np.minimum.at(src, k[by], i[by])
    ally = hit & (i != b) & (i // 5 == b // 5)
    guard = first(ally & (j == src[k]) & (dt < attack[k]))
    respond = first(ally & (j == src[k]) & (dt > attack[k]))
    again = first(kill & (i == b))
    audio = np.zeros((n, 3, 10, 7))
    for u, age in enumerate(AGES):
        window = (dt <= age) & (dt > age - 32)
        for col, (mask, player) in enumerate(
            (
                (fire, i),
                (step, i),
                (hit, i),
                (hit, j),
                (hit & (j == b), i),
                (hit & (i == b), j),
                (hit & (i // 5 == b // 5) & (i != b), j),
            )
        ):
            sel = window & mask
            np.add.at(audio[:, u, :, col], (k[sel], player[sel]), 1)
    t.update(
        future=future,
        loss=loss,
        death=other,
        hit=attack,
        killer=killer,
        src=src,
        guard=guard,
        respond=respond,
        again=again,
        audio=audio,
    )


def assemble():
    z = samples()
    z["grid"] = grid(z)
    z["g"] = frames(z, z["grid"])
    with np.load(OUT / "dahliabank-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        z["paths"] = f["routes"]
    t = trades(z)
    outcomes(z, t)
    h = t["h"]
    b = t["b"]
    m = len(b)
    row = np.arange(m)
    risks = []
    for u, age in enumerate(AGES):
        x = z["grid"][h, 3 + 2 * u]
        live = x[:, :, 5] > 0
        active = live[row, b] & (z["remaining"][h] > age) & (live & (b[:, None] // 5 != SLOT // 5)).any(1)
        if not age:
            assert np.array_equal(active, z["active"][h])
        assert not ((t["loss"] > age) & (t["loss"] <= 128) & ~active).any()
        assert not ((t["hit"] > age) & (t["hit"] <= 128) & ~active).any()
        assert not (active & (t["death"] <= age)).any()
        risks.append(active)
        print(
            "cohort",
            age,
            m,
            "active",
            active.sum(),
            "prior losses",
            (t["loss"] <= age).sum(),
            "pending",
            (active & (t["loss"] <= 128)).sum(),
            "late",
            (active & (t["loss"] <= 128) & (t["loss"] > age + 64)).sum(),
            "hits",
            (active & (t["hit"] <= 128) & (t["hit"] > age)).sum(),
            flush=True,
        )
    t["risk"] = np.stack(risks, axis=1)
    assert not (np.diff(t["risk"].astype(int), axis=1) > 0).any()
    return z, t


def trajectories(z, t):
    # Pack active reads so each scene is loaded only once.
    anchors, reads = np.where(t["risk"])
    df = t["frame"].iloc[anchors].reset_index(drop=True)
    df["seconds"] += reads / 4
    smoke = clouds(df)
    h = t["h"][anchors]
    b = t["b"][anchors]
    n = len(h)
    x = z["grid"][h, 3 + 2 * reads]
    past = z["grid"][h, 1 + 2 * reads]
    velocity = (x[:, :, :3] - past[:, :, :3]).copy()
    velocity[:, :, 2] = 0
    velocity /= np.linalg.norm(velocity, axis=2, keepdims=True).clip(min=62.5) / 62.5
    live = x[:, :, 5] > 0
    assert np.all(past[:, :, 5][live] > 0)
    enemy = live & (b[:, None] // 5 != SLOT // 5)
    team = live & ~enemy
    ready = (x[:, :, 14] <= 0) & (x[:, :, 9] <= 0) & (x[:, :, 8] > 0)
    eye = x[:, :, :3].copy()
    chest = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    chest[:, :, 2] += 45 - 14 * x[:, :, 11]
    look = aim(x)
    raw = np.zeros((n, 13, 10, 7), "f")
    for name, sub in df.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        q, e = np.where(enemy[sub])
        r = sub[q]
        self_ = b[r]
        u, f, j = np.where(team[sub, :, None] & enemy[sub, None, :] & (SLOT[None, :, None] != b[sub, None, None]))
        m = sub[u]
        selected = live[sub]
        for policy in range(3):
            p = eye[sub].copy()
            c = chest[sub].copy()
            v = velocity[sub].copy()
            if policy == 1:
                v = -v
            if policy == 2:
                v[b[sub, None] != SLOT] = 0
            for step in range(5):
                if policy and step == 0:
                    continue
                if step:
                    movers = selected & (np.linalg.norm(v, axis=2) > 0.01)
                    if movers.any():
                        k, slot = np.where(movers)
                        start = p[k, slot]
                        waist = c[k, slot]
                        displacement = v[k, slot]
                        ok = clear(scene, start, start + displacement) & clear(scene, waist, waist + displacement)
                        v[k[~ok], slot[~ok]] = 0
                        p += v
                        c += v
                t0 = policy * 4 + step

                def rays(local, absolute, src, dst, p=p, c=c, scene=scene):
                    if not len(local):
                        return np.zeros((0, 3))
                    start = p[local, src]
                    end = c[local, dst]
                    ok = clear(scene, start, end) | clear(scene, start, p[local, dst])
                    valid = np.flatnonzero(ok)
                    if len(valid):
                        ok[valid] &= ~obscured(smoke, absolute[valid], start[valid], end[valid])
                    aligned = np.exp(
                        -np.rad2deg(np.arccos(dot(unit(end - start), look[absolute, src]).clip(-1, 1))) / 15
                    )
                    return np.column_stack([ok, ok * aligned, ok * aligned * ready[absolute, src]])

                threat = rays(q, r, e, self_)
                response = rays(q, r, self_, e)
                helper = rays(u, m, f, j)
                raw[r, t0, e, :3] = threat
                raw[r, t0, e, 3] = response[:, 2]
                np.maximum.at(raw[:, t0, :, 4], (m, j), helper[:, 0])
                np.maximum.at(raw[:, t0, :, 5], (m, j), helper[:, 2])
                # Separation named at the current projected trader location.
                dirs = unit(p - p[np.arange(len(sub)), b[sub], None])
                cos = dirs @ dirs.transpose(0, 2, 1)
                both = raw[sub, t0, :, 0]
                split = (cos < np.cos(np.pi / 6)) & (both[:, None, :] > 0)
                raw[sub, t0, :, 6] = split.any(2) * both
        del mesh, scene, tri
    bank = np.zeros((*t["risk"].shape, *raw.shape[1:]), "f")
    bank[anchors, reads] = raw
    return bank


def summarise(raw, enemy, rotate=False):
    visible, aimed, hot, response, ally, cover, cross = np.moveaxis(raw, -1, 0)
    if rotate:
        # A cyclic shift of coverage only, never across dead slots.
        q, j = np.where(enemy)
        prev = np.where(enemy, np.cumsum(enemy, axis=1) - 1, 0)
        slot = q * 0 + prev[q, j]
        origin = np.cumsum(enemy.sum(1)) - enemy.sum(1)
        peer = j[origin[q] + (slot + 1) % enemy.sum(1)[q]]
        ally = ally.copy()
        cover = cover.copy()
        ally[q, :, j] = ally[q, :, peer]
        cover[q, :, j] = cover[q, :, peer]
    decay = np.exp(-np.arange(raw.shape[1]) / 3)[None, :, None]

    def peak(v):
        return (v * decay).max(axis=(1, 2))

    count = visible.sum(axis=2)
    threat = np.c_[
        peak(visible),
        visible.max(axis=2).mean(1),
        count.max(1),
        peak(cross),
        peak(aimed),
        peak(hot),
        peak(response),
        peak(hot * (1 - response)),
    ]
    help_ = np.c_[
        peak(visible * ally),
        peak(visible * cover),
        peak(visible * (1 - ally)),
        peak(hot * (1 - ally)),
        peak(hot * cover),
        peak(cross * (1 - ally)),
    ]
    line = peak(visible) > 0
    flags = dict(
        crossfire=peak(cross) > 0,
        line=line,
        support=peak(visible * ally) > 0,
        exposed=peak(visible * (1 - ally)) > 0,
        aimed=peak(hot) > 0.1,
    )
    return threat, help_, flags


def features(z, t, bank, u):
    h, old, b, a = (t[v] for v in ("h", "old", "b", "a"))
    n = len(h)
    row = np.arange(n)
    x = z["grid"][h, 3 + 2 * u]
    past = z["grid"][h, 1 + 2 * u]
    ev = t["audio"][:, u]
    live = x[:, :, 5] > 0
    enemy = live & (b[:, None] // 5 != SLOT // 5)
    ally = live & ~enemy & (b[:, None] != SLOT)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] <= 0) & (x[:, :, 14] <= 0)
    move = x[:, :, :3] - past[:, :, :3]
    g = z["g"][h, u * 2]
    inc = g[row, :, b]
    out = g[row, b]
    prev = z["g"][old, 0]
    before = z["grid"][old, 3]
    close = np.exp(-np.linalg.norm(x[:, :, :3] - x[row, b, None, :3], axis=2) / 650)
    speed = np.linalg.norm(move, axis=2)
    along = unit(x[row, b, None, :3] - x[:, :, :3])
    closing = dot(along, move - move[row, b, None])

    def best(y, mask=enemy):
        return np.where(mask, y, 0).max(1)

    pair_path = z["paths"][h[:, None], 5 * SLOT + b[:, None] % 5, 0]
    back_path = z["paths"][h[:, None], 5 * b[:, None] + SLOT[None, :] % 5, 0]
    allyview = (g[:, :, :, 6] * ally[:, :, None]).max(1)
    compact = np.c_[
        t["frame"].seconds,
        x[row, b][:, [5, 6, 7, 8, 9, 10, 13, 14]],
        b // 5,
        ev[row, b, :4],
        speed[row, b],
        enemy.sum(1),
        ally.sum(1),
        best(close),
        best(close, ally),
        best(close * ready),
        best(close * ev[:, :, 0]),
        best(close * ev[:, :, 1]),
        best(ev[:, :, 4]),
        best(ev[:, :, 5]),
        best(ev[:, :, 6]),
        best(close * speed),
        best(close * closing),
        best(-close * closing),
    ]
    stare = np.c_[
        best(inc[:, :, 1]),
        best(inc[:, :, 2]),
        best(inc[:, :, 3]),
        best(inc[:, :, 4]),
        best(inc[:, :, 6]),
        best(inc[:, :, 7]),
        best(inc[:, :, 6] * ready),
        best(out[:, :, 3]),
        best(out[:, :, 6]),
        best(allyview),
        best(inc[:, :, 3] * allyview),
        best(inc[:, :, 3] * (1 - allyview)),
        best(out[:, :, 6] * ev[:, :, 0]),
    ]
    initial = prev[row, :, b]
    oldhero = prev[row, a, b]
    pos_shift = np.linalg.norm(x[row, b, :3] - before[row, b, :3], axis=1)
    context = np.c_[
        t["delay"],
        (t["delay"] <= 32),
        before[row, b, 5] - x[row, b, 5],
        pos_shift,
        oldhero[:, 0],
        oldhero[:, 3],
        prev[row, b, a, 6],
        best(initial[:, :, 0]),
        best(initial[:, :, 3]),
        best(initial[:, :, 6]),
        best(initial[:, :, 3] * inc[:, :, 3]),
        best((1 - initial[:, :, 3]) * inc[:, :, 3]),
    ]
    nav = np.column_stack(
        [best(pair_path[:, :, i]) for i in (1, 2, 3, 5, 7, 9, 11)] + [best(back_path[:, :, i]) for i in (3, 5, 11)]
    )
    raw = bank[:, u]
    ref, base, now = summarise(raw[:, :1], enemy)
    fwd, cover, flags = summarise(raw[:, 1:5], enemy)
    _, shuffled, _ = summarise(raw[:, 1:5], enemy, True)
    back, reverse, _ = summarise(raw[:, 5:9], enemy)
    self_, self_cover, _ = summarise(raw[:, 9:13], enemy)
    core = np.c_[compact, stare, ref, base]
    static = np.c_[core, context, nav]
    joint = np.c_[static, fwd, cover]
    models = dict(
        near=compact,
        static=static,
        joint=joint,
        threat=np.c_[static, fwd],
        rotate=np.c_[static, fwd, shuffled],
        reverse=np.c_[static, back, reverse],
        solo=np.c_[static, self_, self_cover],
        no_history=np.c_[core, nav, fwd, cover],
        no_nav=np.c_[core, context, fwd, cover],
    )
    flags.update(new_line=~now["line"] & flags["line"], static_cross=now["crossfire"], clear=~flags["line"])
    if u:
        start = z["grid"][h, 3]
        oldinc = z["g"][h, 0][row, :, b]
        change = t["audio"][:, u] - t["audio"][:, 0]
        fresh = np.c_[
            start[row, b, 5] - x[row, b, 5],
            np.linalg.norm(x[row, b, :3] - start[row, b, :3], axis=1),
            np.linalg.norm(aim(x[row, b]) - aim(start[row, b]), axis=1),
            best(inc[:, :, 6] - oldinc[:, :, 6]),
            best(oldinc[:, :, 6] - inc[:, :, 6]),
            best(change[:, :, 0]),
            best(change[:, :, 1]),
            best(change[:, :, 6]),
            ev[row, b, 3],
            change[row, b, 0],
            best(change[:, :, 0], ally),
        ]
        models["fresh"] = np.c_[joint, fresh]
    return models, flags


def prior_horizon(t, rows):
    # Compare two clocks on the same trade anchors and labels.
    end = t["loss"] <= 128
    truncated = t["loss"] + t["delay"] <= 128
    lag = t["delay"]
    for tag, q in (("all", lag > 0), ("1_32", lag <= 32), ("33_64", (lag > 32) & (lag <= 64)), ("65_128", lag > 64)):
        diff = end[q].astype(float) - truncated[q]
        rows.append(
            dict(
                task="horizon",
                age=0,
                scope=tag,
                n=q.sum(),
                events=end[q].sum(),
                prior=truncated[q].sum(),
                gain=diff.mean(),
                rate=end[q].mean(),
                **stats(t["frame"].iloc[q], diff),
            )
        )


def contact_chain(z, t, u, fields, split, methods, held, rows):
    # Price late losses on *all* active reads via a potential new hit.
    age = AGES[u]
    risk = t["risk"][:, u]
    h = t["h"]
    fit = z["train"][split][:, h] & risk
    test = z["test"][split][:, h] & risk
    hit = t["future"][:, u] <= 128
    loss = (t["loss"] > age) & (t["loss"] <= 128)
    late = loss & (t["loss"] > age + 64)
    assert not (loss & ~hit).any()
    choice = ("joint", "static") if split == "strict" else ("joint",)
    active = risk & held
    for name in choice:
        p = np.zeros((len(h), 4))
        for tr, te in zip(fit, test, strict=True):
            if not te.any():
                continue

            def model(mask, y, tx=fields[name], test_rows=te):
                f = normalize(tx, mask)
                return expit(f[test_rows] @ logistic(f[mask], y[mask], penalty=80))

            damage = model(tr, hit)
            convert = model(tr & hit, loss)
            # No realized future hit, death or duration enters the held score.
            p[te, 0] = damage * convert
            p[te, 1] = damage * loss[tr & hit].mean()
            p[te, 2] = p[te, 0] * model(tr & loss, late)
            p[te, 3] = p[te, 0] * late[tr & loss].mean()
        if name == "joint" and split == "strict":
            for k, label, yes in ((0, "loss", loss), (2, "late", late)):
                calls(z, t, u, None, yes, label, active, {"branch": p[:, k]}, rows)
        for j in range(4):
            key = "loss" if j < 2 else "late"
            base = methods[key][name][active]
            truth = (loss if j < 2 else late)[active]
            val = p[active, j]
            d = (base - truth) ** 2 - (val - truth) ** 2
            rows.append(
                dict(
                    task="chain",
                    age=age,
                    split=split,
                    target=key,
                    scope="active",
                    ref=name,
                    model="branch" if j % 2 == 0 else "constant",
                    n=active.sum(),
                    events=truth.sum(),
                    rate=truth.mean(),
                    forecast=val.mean(),
                    score=np.mean((val - truth) ** 2),
                    base=np.mean((base - truth) ** 2),
                    gain=d.mean(),
                    **stats(t["frame"].iloc[active], d),
                )
            )


def follow(z, t, fields, bank, rows):
    # Support line to the actual incoming attacker is a diagnostic only.
    exposed = t["hit"] <= 128
    y = t["respond"] <= 128
    assert not (y & ~exposed).any()
    ids = np.flatnonzero(exposed)
    matches = bank[ids, 0, 1:5, t["src"][ids]]
    alert = (matches[:, :, 0] > 0).any(1)
    direct = (matches[:, :, 0] * matches[:, :, 4] > 0).any(1)
    for label, mask in (("same_support", direct), ("same_none", alert & ~direct), ("same_missing", ~alert)):
        ix = ids[mask]
        if not len(ix):
            continue
        rows.append(
            dict(
                task="observed",
                age=0,
                scope=label,
                n=len(ix),
                events=y[ix].sum(),
                rate=y[ix].mean(),
                follow_saved=(y[ix] & (t["loss"][ix] > 128)).sum(),
                follow_after_loss=(y[ix] & (t["respond"][ix] > t["loss"][ix])).sum(),
                follow_before_loss=(y[ix] & (t["respond"][ix] < t["loss"][ix]) & (t["loss"][ix] <= 128)).sum(),
            )
        )
    # Separately estimate the joint event in advance. Mask sole survivors.
    h = t["h"]
    possible = t["risk"][:, 0] & z["mate"][h].any(1)
    assert not (y & ~possible).any()
    for split in ("strict", "maps", "teams", "extra"):
        fit = z["train"][split][:, h] & possible
        test = z["test"][split][:, h] & possible
        models = {}
        for name in ("static", "joint", "threat", "rotate", "reverse"):
            p = np.zeros(len(h))
            for tr, te in zip(fit, test, strict=True):
                if not te.any():
                    continue
                f = normalize(fields[name], tr)
                p[te] = expit(f[te] @ logistic(f[tr], y[tr], penalty=80))
            models[name] = p
        p = models["joint"]
        for ref, base in models.items():
            if ref == "joint":
                continue
            q = z["test"][split][:, h].any(0)
            truth = y[q]
            d = (base[q] - truth) ** 2 - (p[q] - truth) ** 2
            rows.append(
                dict(
                    task="follow",
                    age=0,
                    scope="all",
                    target="response",
                    split=split,
                    ref=ref,
                    model="joint",
                    n=q.sum(),
                    events=truth.sum(),
                    rate=truth.mean(),
                    forecast=p[q].mean(),
                    base=np.mean((base[q] - truth) ** 2),
                    score=np.mean((p[q] - truth) ** 2),
                    gain=d.mean(),
                    **stats(t["frame"].iloc[q], d),
                )
            )
        if split == "strict":
            calls(z, t, 0, None, y, "response", possible, models, rows)


def fits(z, t, u, fields, split):
    h = t["h"]
    age = AGES[u]
    mask = t["risk"][:, u]
    train = z["train"][split][:, h]
    test = z["test"][split][:, h]
    held = test.any(0)
    assert test.sum(0).max() == 1 and not (test & train).any()
    labels = dict(loss=t["loss"] <= 128, late=(t["loss"] <= 128) & (t["loss"] > age + 64), incoming=t["hit"] <= 128)
    risk = dict(loss=mask, late=mask, incoming=mask & (t["hit"] > age))
    bank = {}
    for name in fields:
        if split != "strict" and name not in ("joint", "static", "reverse", "stale"):
            continue
        if name in ("joint", "static", "stale"):
            keys = list(labels) if split == "strict" else ["loss", "late"]
        else:
            keys = ["loss"]
        for key in keys:
            bank.setdefault(key, {})[name] = np.zeros(len(h))
    for tr, te in zip(train, test, strict=True):
        if not (te & mask).any():
            continue
        for name, x in fields.items():
            keys = [k for k, v in bank.items() if name in v]
            if not keys:
                continue
            for key in keys:
                fit = tr & risk[key]
                out = te & risk[key]
                if not out.any():
                    continue
                f = normalize(x, fit)
                coef = logistic(f[fit], labels[key][fit], penalty=80)
                bank[key][name][out] = expit(f[out] @ coef)
    return held, bank, labels, risk


def slot(k):
    return "none" if k < 0 or k >= 10 else ("T" if k < 5 else "CT") + str(k % 5 + 1)


def replay(z, t, u, ix, bank, flags, reason):
    k = t["old"][ix]
    rec = t["frame"].iloc[ix]
    print(
        "example",
        reason,
        AGES[u],
        rec["demo"],
        rec["round"],
        round(rec.seconds + u / 4, 4),
        "r",
        t["r"][ix],
        "origin",
        z["tick"][k],
        "trade",
        t["tick"][ix],
        slot(t["a"][ix]),
        "killed",
        slot(z["j"][k]),
        "trader",
        slot(t["b"][ix]),
        "exposure",
        [name for name in ("new_line", "crossfire", "support", "aimed") if flags[name][ix]],
        "risk",
        {key: round(float(v[ix]), 3) for key, v in bank.items() if key in ("joint", "static", "reverse", "stale")},
        "hit",
        t["hit"][ix],
        slot(t["src"][ix]),
        "loss",
        t["loss"][ix],
        slot(t["killer"][ix]),
        "respond",
        t["respond"][ix],
        flush=True,
    )


def calls(z, t, u, flags, y, key, active, bank, rows):
    age = AGES[u]
    r = t["r"]
    lag = t[{"incoming": "hit", "response": "respond"}.get(key, "loss")] - age
    cuts = (0.1, 0.2) if key in ("late", "response") else (0.2, 0.4, 0.6)
    for cut in cuts:
        for model in ("static", "joint", "stale", "branch"):
            if model not in bank:
                continue
            p = bank[model]
            order = np.lexsort((t["b"], -p, t["tick"], r))
            sel = order[active[order] & (p[order] >= cut)]
            picks = sel[np.unique(r[sel], return_index=True)[1]]
            if not len(picks):
                continue
            hits = picks[y[picks]]
            late = hits[lag[hits] > 64]
            rows.append(
                dict(
                    task="calls",
                    split="strict",
                    age=age,
                    target=key,
                    model=model,
                    cut=cut,
                    n=len(picks),
                    events=len(hits),
                    rate=len(hits) / len(picks),
                    late=len(late),
                    wrong=len(picks) - len(hits),
                    forecast=p[picks].mean(),
                    lead=lag[hits].mean() / 64 if len(hits) else np.nan,
                )
            )
            if key == "loss" and cut == 0.4 and model == "joint" and u != 1:
                miss = picks[~y[picks]]
                for label, ids in (("late", late), ("miss", miss), ("cross", hits[flags["crossfire"][hits]])):
                    if len(ids):
                        ranked = np.argsort(-(p[ids] - bank["static"][ids]))
                        for ix in ids[ranked[:2]]:
                            replay(z, t, u, ix, bank, flags, label)


def describe(t, u, flags, rows):
    age = AGES[u]
    mask = t["risk"][:, u]
    loss = t["loss"] <= 128
    rows.append(
        dict(
            task="accounting",
            age=age,
            n=len(loss),
            rounds=np.unique(t["r"]).size,
            events=loss.sum(),
            active=mask.sum(),
            prior=(t["loss"] <= age).sum(),
            pending=(loss & mask).sum(),
            resolved_clear=(~mask & ~loss).sum(),
            rate=loss.mean(),
        )
    )
    assert (loss & ~mask).sum() == (t["loss"] <= age).sum()
    scopes = dict(all=mask, **flags)
    scopes["no_support"] = flags["line"] & ~flags["support"]
    for key, sel in scopes.items():
        q = sel & mask
        if not q.any():
            continue
        hurt = q & (t["hit"] > age) & (t["hit"] <= 128)
        ret = hurt & (t["respond"] <= 128)
        rows.append(
            dict(
                task="cohort",
                age=age,
                scope=key,
                n=q.sum(),
                events=loss[q].sum(),
                rate=loss[q].mean(),
                late=(loss[q] & (t["loss"][q] > age + 64)).sum(),
                contacts=hurt.sum(),
                ally_first=(hurt & (t["guard"] <= 128)).sum(),
                follow=ret.sum(),
                follow_saved=(ret & ~loss).sum(),
                follow_before_loss=(ret & loss & (t["respond"] < t["loss"])).sum(),
                follow_after_loss=(ret & loss & (t["respond"] > t["loss"])).sum(),
                another_kill=(t["again"][q] <= 128).sum(),
            )
        )


def analyse(z, t, u, fields, flags, rows):
    age = AGES[u]
    describe(t, u, flags, rows)
    for split in ("strict", "maps", "teams", "extra"):
        held, bank, labels, risk = fits(z, t, u, fields, split)
        contact_chain(z, t, u, fields, split, bank, held, rows)
        for key, methods in bank.items():
            y = labels[key]
            active = held & risk[key]
            if split == "strict":
                assert held.all()
                calls(z, t, u, flags, y, key, active, methods, rows)
            for ref, base in methods.items():
                if ref == "joint":
                    continue
                model = methods["joint"]
                scopes = {"active": active}
                if not u and key == "loss":
                    scopes["all"] = held
                if split == "strict" and key == "loss" and ref == "static":
                    scopes.update(
                        new_line=active & flags["new_line"],
                        line=active & flags["line"],
                        no_incoming=active & (t["hit"] > age),
                        first=active & ~t["frame"].duplicated(["series", "demo", "round"]).to_numpy(),
                    )
                for tag, q in scopes.items():
                    if not q.any():
                        continue
                    yy = y[q]
                    p = model[q]
                    d = (base[q] - yy) ** 2 - (p - yy) ** 2
                    bins = np.searchsorted([0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70], p)
                    rows.append(
                        dict(
                            task="score",
                            split=split,
                            age=age,
                            scope=tag,
                            target=key,
                            model="joint",
                            ref=ref,
                            n=q.sum(),
                            events=yy.sum(),
                            rate=yy.mean(),
                            forecast=p.mean(),
                            ece=np.abs(np.bincount(bins, weights=p - yy)).sum() / len(p),
                            score=np.mean((p - yy) ** 2),
                            base=np.mean((base[q] - yy) ** 2),
                            gain=d.mean(),
                            **stats(t["frame"].iloc[q], d),
                        )
                    )
                    if key == "loss" and tag == "active" and (split == "strict" or ref == "static"):
                        print(
                            split,
                            age,
                            ref,
                            *[round(float(rows[-1][j]), 6) for j in ("score", "gain", "series_low", "series_high")],
                            flush=True,
                        )


def main():
    z, t = assemble()
    bank = trajectories(z, t)
    rows = []
    prior_horizon(t, rows)
    for u in range(len(AGES)):
        fields, flags = features(z, t, bank, u)
        if u == 0:
            stale = fields["joint"]
            follow(z, t, fields, bank, rows)
        else:
            fields["stale"] = stale
        analyse(z, t, u, fields, flags, rows)
    pd.DataFrame(rows).to_csv(OUT / "peonycue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
