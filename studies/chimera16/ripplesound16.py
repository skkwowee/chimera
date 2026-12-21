"""Fresh preplant injuries in development. Predict the next support action.

Use the live shooter and victim at the end of the injury tick. All steps
and gunfire features predate that tick. A step is a recorded player_sound
message. Use the latest message per emitter per half second with linearly
interpolated player positions and a nominal 1100-unit radius. Weight gun
reports by distance. None of this establishes audibility or perception.
Replays may omit sound events. Static rays and smoke ellipsoids plus
angles and a flash field approximate sight. A teammate crossing near
the injury position does not prove assistance or reaction to the cue.

A fresh hit follows 64 ticks with no opposing firearm injury to that
victim. Multiple episodes can overlap. Arrival means closing from at
least 600 units to within 450 units of the frozen injury location, at
a sampled live pose within 128 ticks. Fire means firing in +1..64
among teammates silent from -32 through 0. Early additionally requires
firing before the next injury to the victim. Same and different name
the recipient of the helper's first opposing gun damage in that second
(tied first recipients count neither). Assist uses any opposing firearm
damage to this shooter within 128 ticks, regardless of previous fire.
Short rounds and deaths without the event remain negative. Safe means
no further positive opposing firearm damage to this victim by 128 ticks,
not guaranteed survival. Win is for the victim's team.

Base uses live state, velocity, aim and lines to the two principals.
Local also controls engagement with other enemies and nonlinear proximity.
Team_local adds half-second team and principal emission flags and counts.
Wave adds own steps and gun reports over both bins. Real adds possible
receipts. Fake substitutes another teammate's receipts where possible.
In episode fits, own and receipt fields are those of victim and shooter.
React adds approach and turn multiplied by the older cue, using motion
from -32 to -1 versus earlier motion -64 to -32 for the timing control.
Clipped ridge refits exclude both teams, tournament and map. Positive
gain is reference minus model Brier. Intervals resample whole series
with fits held fixed. Call rows use first crossing per round with highest
probability tie-break, and intervals describe precision. Shooter and
others count any hits within one second, so may overlap. First restricts
to the first eligible injury per round. Obscured requires a blocked
helper-to-shooter line at injury. Residual rows show firing rate minus
the team_local estimate by personal prior emissions.

"""

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development
from recoverfield16 import rays
from refugegrid16 import read

FILE = OUT / "ripplesound-local.npz"
SLOT = np.arange(10)


def load():
    z = read()
    live = z["x"][:, 5, :, 5] > 0
    assert z["off"][5] == 0
    u = np.arange(len(live))
    use = live[u, z["i"]] & live[u, z["j"]]
    print("eligible", use.sum(), flush=True)
    return {key: (v if key == "off" else v[use]) for key, v in z.items()}


def cues(z):
    with np.load(OUT / "popfire-local.npz") as f:
        assert len(f["done"]) == 83
        raw = f["events"]
    raw = raw[raw[:, 2] >= 0]
    n = len(z["r"])
    age = np.full((n, 2, 2, 10), 999, int)
    counts = np.zeros_like(age)
    first = np.full((n, 10), 999, int)
    reply = first.copy()
    elsewhere = first.copy()
    loss = first.copy()
    now = np.zeros_like(first, bool)
    victim_loss = np.full(n, 999, int)
    messages = np.zeros(n, int)
    for a, (r, t, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, dmg = raw[lo:hi].T
        dt = tick - t
        step = kind == 3
        shot = (gun == 1) & (kind == 2)
        harm = (kind == 0) & (gun == 1) & (dmg > 0) & (dst >= 0) & (src // 5 != dst // 5)
        assert ((dt == 0) & harm & (src == i) & (dst == j)).any()
        back = (dt < 0) & (dt >= -64) & (shot | step)
        addr = ((-dt[back] - 1) // 32, shot[back].astype(int), src[back])
        np.minimum.at(age[a], addr, -dt[back])
        np.add.at(counts[a], addr, 1)
        now[a, src[shot & (dt == 0)]] = True
        future = (dt > 0) & (dt <= 128)
        for dest, mask in [(first, shot), (reply, harm & (dst == i)), (elsewhere, harm & (dst != i))]:
            use = future & mask
            np.minimum.at(dest[a], src[use], dt[use])
        use = future & harm & (src == i)
        np.minimum.at(loss[a], dst[use], dt[use])
        victim_loss[a] = dt[future & harm & (dst == j)].min(initial=999)
        messages[a] = step.sum()
    return dict(
        age=age,
        elsewhere=elsewhere,
        counts=counts,
        first=first,
        reply=reply,
        loss=loss,
        now=now,
        victim_loss=victim_loss,
        messages=messages,
    )


def cache(d, z):
    if FILE.exists():
        with np.load(FILE) as f:
            for key in ("r", "tick", "i", "j"):
                np.testing.assert_array_equal(z[key], f[key])
            if "elsewhere" in f.files:
                return dict(f)
    x = z["x"][:, :6].copy()
    # An absent tick holds the preceding sample only.
    for t in range(1, 6):
        bad = (x[:, t, :, 5] <= 0) & (x[:, 5, :, 5] > 0)
        x[:, t][bad] = x[:, t - 1][bad]
    assert (x[:, :, :, 5][np.broadcast_to(x[:, 5:6, :, 5] > 0, x.shape[:3])] > 0).all()
    frame = d.iloc[np.repeat(z["r"], 2)].reset_index(drop=True)
    clock = ((z["tick"] - z["start"])[:, None] + np.array([-32, 0])) / 64
    sample = x[:, [1, 5]].reshape(-1, 10, x.shape[3])
    clear, smoke = rays(frame, sample, clock.ravel())
    val = dict(clear=(clear & ~smoke).reshape(-1, 2, 10, 10), angle=degrees(sample).reshape(-1, 2, 10, 10), x=x)
    val.update(cues(z))
    val.update({k: z[k] for k in ("r", "tick", "i", "j")})
    np.savez(FILE, **val)
    return val


def norm(x):
    return np.linalg.norm(x, axis=-1)


def cycle(mask):
    # Next eligible slot on the same side, or self if alone.
    result = np.broadcast_to(SLOT, mask.shape).copy()
    for offset in [4, 3, 2, 1]:
        other = 5 * (SLOT // 5) + (SLOT + offset) % 5
        result = np.where(mask[:, other], other, result)
    return result


def positions(z, f, age):
    # age is one value per emitting player. No position at or after
    # impact is used. Missing emissions have zero weight downstream.
    stamp = -np.minimum(age, 64)
    k = np.searchsorted(z["off"][:5], stamp).clip(1, 4)
    t0 = z["off"][k - 1]
    alpha = (stamp - t0) / (z["off"][k] - t0)
    u = np.arange(len(stamp))[:, None]
    old = f["x"][u, k - 1, :, :3]
    new = f["x"][u, k, :, :3]
    pos = old + alpha[:, :, None, None] * (new - old)
    source = pos[u, SLOT, SLOT]
    return norm(pos - source[:, :, None, :]).transpose(0, 2, 1)


def design(z, f):
    x = f["x"]
    present = x[:, 5]
    live = present[:, :, 5] > 0
    r = z["r"]
    u = np.arange(len(r))[:, None]
    j = z["j"][:, None]
    i = z["i"][:, None]
    side = j // 5 == SLOT // 5
    helper = live & side & (j != SLOT)
    enemy = live & ~side & (i != SLOT)
    alt = cycle(helper | enemy)

    def pack(*vals):
        return np.stack(np.broadcast_arrays(*vals), axis=2).astype("f")

    def side_total(v):
        return (v * live).reshape(len(r), 2, 5).sum(2)[u, SLOT // 5]

    hp = present[:, :, 5] / 100
    gear = present[:, :, 7] / 5000
    clock = (z["tick"] - z["start"])[:, None] / 64
    count = side_total(live)
    capacity = side_total(hp)
    buy = side_total(gear)
    size = pack(
        side,
        live,
        count,
        capacity,
        buy,
        count.sum(1, keepdims=True) / 5,
        capacity.sum(1, keepdims=True) / 5,
        buy.sum(1, keepdims=True) / 5,
        clock / 100,
        z["dmg"][:, None] / 100,
        hp,
        gear,
        present[:, :, 6] / 100,
        present[:, :, 8] > 0,
        present[:, :, 9],
        present[:, :, 10],
        present[:, :, 11],
        present[:, :, 14] > 0,
        SLOT < 5,
    )
    move = (present[:, :, :3] - x[:, 1, :, :3]) / 125
    previous = (x[:, 1, :, :3] - x[:, 0, :, :3]) / 125
    speed = norm(move)
    short = (present[:, :, :3] - x[:, 2, :, :3]) / 62.5
    geometry = [pack(speed, norm(previous), norm(short), speed - norm(previous))]
    sight = []
    # Both specific injured actors are public at this spectator clock.
    for actor in [i, j]:
        delta = present[u, actor, :3] - present[:, :, :3]
        dist = norm(delta)
        vec = delta / dist[:, :, None].clip(min=1)
        near = np.exp(-dist / 700)
        advance = (vec * move).sum(2)
        geometry.append(
            pack(
                near,
                near**2,
                np.minimum(dist, 3500) / 2000,
                abs(delta[:, :, 2]).clip(max=500) / 128,
                advance,
                (vec * short).sum(2),
                (vec * previous).sum(2),
                near * advance,
                hp[u, actor],
                gear[u, actor],
                speed[u, actor],
            )
        )
        for time in [0, 1]:
            a = f["angle"][u, time, SLOT, actor]
            b = f["angle"][u, time, actor, SLOT]
            front = f["clear"][u, time, SLOT, actor]
            back = f["clear"][u, time, actor, SLOT]
            sight.append(
                pack(front, back, np.exp(-a / 20), np.exp(-b / 20), front * np.exp(-a / 8), back * np.exp(-b / 8))
            )
    view = np.concatenate([size, *geometry, *sight], axis=2)
    # Last and previous half seconds of strictly pre-injury emissions.
    # Control possible engagement with *other* opponents as well as
    # movement across the arrival boundary (frozen injury location).
    enemy_live = live[:, None, :] & (SLOT[:, None] // 5 != SLOT[None, :] // 5)
    separation = norm(present[:, :, None, :3] - present[:, None, :, :3])
    density = enemy_live * np.exp(-separation / 800)
    aim = f["clear"][:, 1] * np.exp(-f["angle"][:, 1] / 15)
    dv = present[u, j, :3] - present[:, :, :3]
    span = norm(dv)
    radial = (move * dv).sum(2) / span.clip(min=1)
    projected = norm(dv - 3 * move)
    relevant = (span >= 600) & (span < 1000)
    gate = relevant * radial.clip(min=0)
    local = pack(
        gate,
        relevant,
        (span >= 600) & (projected < 450),
        np.exp(-projected / 450),
        radial.clip(min=0),
        speed * relevant,
        density.sum(2),
        density.max(2),
        (aim * enemy_live).max(2),
        (aim.transpose(0, 2, 1) * enemy_live).max(2),
        (density * (speed[:, None, :])).sum(2),
        (density * (present[:, None, :, 5] < 100)).sum(2),
        ((separation <= 1100) & enemy_live).sum(2),
        ((separation <= 1100) & enemy_live & (speed[:, None, :] > 0.65)).sum(2),
    )
    signals = []
    activity = []
    own = []
    for bin_id in [0, 1]:
        columns = []
        emit = f["counts"][:, bin_id]
        on = emit > 0
        own.append(pack(on[:, 0], on[:, 1], emit[:, 1].clip(max=8) / 4))
        activity.append(
            pack(
                (on[:, 0] * side).sum(1)[:, None],
                (on[:, 1] * side).sum(1)[:, None],
                (on[:, 0] * ~side).sum(1)[:, None],
                (on[:, 1] * ~side).sum(1)[:, None],
                on[u, 0, i],
                on[u, 1, i],
                on[u, 0, j],
                on[u, 1, j],
            )
        )
        for kind in [0, 1]:
            dist = positions(z, f, f["age"][:, bin_id, kind])
            mass = (dist <= 1100) if kind == 0 else np.exp(-dist / 1000)
            cue = mass * on[:, kind, None, :] * (SLOT[None, :] != SLOT[:, None])
            same = SLOT[None, :] // 5 == SLOT[:, None] // 5
            columns.append(pack(cue[u, SLOT, i], cue[u, SLOT, j], (cue * same).sum(2), (cue * ~same).sum(2)))
        signals.append(np.concatenate(columns, axis=2))

    # Compare movements after earlier reports (ticks -64 to -33)
    # with movements in the interval containing the report. Bearing
    # is fixed at -32. Power is limited for long interrupted episodes.
    def response(a, b):
        start = x[:, a]
        end = x[:, b]
        travel = (end[:, :, :2] - start[:, :, :2]) / 125
        parts = []
        for k, actor in enumerate([i, j]):
            vec = x[u, 1, actor, :2] - x[:, 1, :, :2]
            vec /= norm(vec)[:, :, None].clip(min=1)

            def face(p, vec=vec):
                yaw = np.deg2rad(p[:, :, 3])
                return (np.stack([np.cos(yaw), np.sin(yaw)], 2) * vec).sum(2)

            turn = face(end) - face(start)
            approach = (travel * vec).sum(2)
            for col in [k, k + 4]:
                cue = signals[1][:, :, col]
                parts.extend([cue * turn, cue * approach])
        return pack(*parts)

    before = response(0, 1)
    after = response(1, 4)
    activity = [np.broadcast_to(a, (*live.shape, a.shape[2])) for a in activity]
    all_signals = np.concatenate(signals, axis=2)
    risk = pack(x[:, 1, :, 5] > present[:, :, 5], x[:, 0, :, 5] > x[:, 1, :, 5])
    return dict(
        view=view,
        helper=helper,
        local=local,
        enemy=enemy,
        alt=alt,
        signals=all_signals,
        after=after,
        before=before,
        activity=np.concatenate(activity, 2),
        own=np.concatenate(own, 2),
        risk=risk,
    )


def labels(z, f, w):
    n = len(z["r"])
    u = np.arange(n)
    j = z["j"]
    victim = f["x"][u, 5, j, :3]
    active = (z["off"] > 0) & (z["off"] <= 128)
    y = z["x"][:, active]
    dist = norm(y[:, :, :, :3] - victim[:, None, None])
    close = (dist <= 450) & (y[:, :, :, 5] > 0)
    first = np.where(close, z["off"][active][None, :, None], 999).min(1)
    far = norm(f["x"][:, 5, :, :3] - victim[:, None]) >= 600
    silent = ~(f["now"] | (f["counts"][:, 0, 1] > 0))
    arrival = (first <= 128) & far
    help_any = f["reply"] <= 128
    return dict(
        arrival=arrival,
        far=far,
        silent=silent,
        first=first,
        assist=help_any,
        fire=f["first"] <= 64,
        same=(f["reply"] <= 64) & (f["reply"] < f["elsewhere"]),
        different=(f["elsewhere"] <= 64) & (f["elsewhere"] < f["reply"]),
        early=(f["first"] <= 64) & (f["first"] < f["victim_loss"][:, None]),
    )


def helperbank(z, w):
    row, col = np.where(w["helper"])
    peer = w["alt"][row, col]
    actual = w["signals"][row, col]
    own = w["own"][row, col]
    return (
        row,
        col,
        dict(
            view=w["view"][row, col],
            local=w["local"][row, col],
            risk=w["risk"][row, col],
            team=w["activity"][row, col],
            own=own,
            other=w["own"][row, peer],
            now=actual[:, :8],
            lag=actual[:, 8:],
            peer=w["signals"][row, peer],
            after=w["after"][row, col],
            before=w["before"][row, col],
            rotated=w["after"][row, peer],
        ),
    )


def injurybank(z, w):
    row = np.arange(len(z["r"]))
    j = z["j"]
    i = z["i"]
    v = w["view"]

    def actors(value):
        return np.c_[value[row, j], value[row, i]]

    def groups(value):
        return np.column_stack([(value * mask[:, :, None]).sum(1) / 4 for mask in [w["helper"], w["enemy"]]])

    # Compact movement, equipment and sight summaries for the other eight.
    support = groups(v[:, :, [10, 12, 19, 21, 23, 30, 31, 34, 41, 51, 55, 63]])
    live = v[:, :, 1] > 0
    nxt = cycle(live)

    def alt(value):
        return actors(value[row[:, None], nxt])

    signals = actors(w["signals"])
    return row, dict(
        view=np.c_[actors(v), support],
        local=groups(w["local"]),
        risk=actors(w["risk"]),
        team=w["activity"][:, 0],
        own=actors(w["own"]),
        other=alt(w["own"]),
        now=np.c_[signals[:, :8], signals[:, 16:24]],
        lag=np.c_[signals[:, 8:16], signals[:, 24:]],
        peer=alt(w["signals"]),
        after=np.c_[actors(w["after"]), groups(w["after"])],
        before=np.c_[actors(w["before"]), groups(w["before"])],
        rotated=np.c_[alt(w["after"]), groups(w["after"])],
    )


def blocks(bank):
    cols = {}
    n = 0
    for k, v in bank.items():
        cols[k] = np.arange(n, n + v.shape[1])
        n += v.shape[1]
    x = np.column_stack(list(bank.values())).astype(float)

    def ix(*args):
        return np.concatenate([cols[k] for k in args])

    base = ix("view", "risk")
    team = ix("view", "risk", "team")
    action = np.r_[team, cols["own"]]
    now = cols["now"]
    lag = cols["lag"]
    assigned = np.r_[action, now, lag]
    # Keep the same column counts and signal ordering in all controls.
    step = now[np.arange(len(now)) % 8 < 4]
    gun = now[np.arange(len(now)) % 8 >= 4]
    keys = dict(
        base=base,
        team=team,
        action=action,
        other=np.r_[team, cols["other"]],
        recent=np.r_[action, now],
        stale=np.r_[action, lag],
        steps=np.r_[action, step],
        guns=np.r_[action, gun],
        assigned=assigned,
        peer=np.r_[action, cols["peer"]],
        after=np.r_[assigned, cols["after"]],
        before=np.r_[assigned, cols["before"]],
        rotated=np.r_[assigned, cols["rotated"]],
    )
    # Additional individual controls answer whether the flag assigned
    # to this slot matters after accounting for all observed motion.
    keys["local"] = np.r_[base, cols["local"]]
    keys["team_local"] = np.r_[team, cols["local"]]
    keys["other_local"] = np.r_[keys["other"], cols["local"]]
    keys["wave"] = np.r_[action, cols["local"]]
    keys["real"] = np.r_[assigned, cols["local"]]
    keys["fake"] = np.r_[keys["peer"], cols["local"]]
    keys["react"] = np.r_[keys["after"], cols["local"]]
    keys["earlier"] = np.r_[keys["before"], cols["local"]]
    keys["steps_only"] = np.r_[keys["wave"], step, lag[np.arange(len(lag)) % 8 < 4]]
    keys["guns_only"] = np.r_[keys["wave"], gun, lag[np.arange(len(lag)) % 8 >= 4]]
    atom = cols["own"]
    keys["personal_steps"] = np.r_[keys["team_local"], atom[np.arange(len(atom)) % 3 == 0]]
    keys["personal_guns"] = np.r_[keys["team_local"], atom[np.arange(len(atom)) % 3 != 0]]
    return x, keys


def train(d, r, bank, y):
    x, keys = blocks(bank)
    assert np.isfinite(x).all()
    target = np.column_stack(list(y.values())).astype(float)
    h = target.shape[1]
    # Ridge linear probability fits, with training sufficient statistics
    # by whole series-map blocks. Clip after prediction.
    code = d.iloc[r].groupby(["series", "map"]).ngroup().to_numpy()
    first = np.unique(code, return_index=True)[1]
    n = x.shape[1]
    gram = np.empty((len(first), n, n + h))
    for k in range(len(first)):
        use = code == k
        gram[k] = x[use].T @ np.c_[x[use], target[use]]
    pred = np.empty((len(r), len(keys), h))
    seen = np.zeros(len(r), bool)
    for a, b in partners(d, r, 0, "both", True):
        assert not seen[b].any()
        seen[b] = True
        np.testing.assert_array_equal(a, a[first][code])
        normal = gram[a[first]].sum(0)
        beta = np.zeros((n, len(keys), h))
        for k, col in enumerate(keys.values()):
            mat = normal[col][:, col] + 40 * np.eye(len(col))
            beta[col, k] = np.linalg.solve(mat, normal[col, n:])
        pred[b] = (x[b] @ beta.reshape(n, -1)).reshape(b.sum(), len(keys), h)
    assert seen.all()
    return {tag: {key: pred[:, j, k].clip(0, 1) for j, key in enumerate(keys)} for k, tag in enumerate(y)}


def fitall(d, z, f, w, l):
    r = z["r"]
    a, b, bank = helperbank(z, w)
    out = {}
    for use, group in [
        (l["far"][a, b], ["arrival"]),
        (l["silent"][a, b], ["fire", "early", "same", "different"]),
        (a >= 0, ["assist"]),
    ]:
        targets = {k: l[k][a[use], b[use]] for k in group}
        pred = train(d, r[a[use]], {k: v[use] for k, v in bank.items()}, targets)
        for key, t in targets.items():
            out[key] = (a[use], b[use], t, pred[key])
    row, episode = injurybank(z, w)
    victim = z["j"]
    labels = dict(
        safe=f["victim_loss"] > 128,
        win=d.win.to_numpy()[r] == (victim < 5),
        any_arrival=(w["helper"] & l["arrival"]).any(1),
        helped=(w["helper"] & l["assist"]).any(1),
    )
    pred = train(d, r, episode, labels)
    for key, t in labels.items():
        out[key] = (row, victim, t, pred[key])
    return out


def intervals(d, r, values):
    code = pd.factorize(d.series.to_numpy()[r])[0]
    n = code.max() + 1
    group = np.zeros((n, values.shape[1]))
    np.add.at(group, code, values)
    amount = np.bincount(code)
    omits = ((group.sum(0) - group) / (len(r) - amount)[:, None]).min(0)
    boot = np.random.default_rng(16).multinomial(n, np.ones(n) / n, size=4000)
    lo, hi = np.quantile((boot @ group) / (boot @ amount)[:, None], [0.025, 0.975], axis=0)
    return lo, hi, omits, n


def score(d, z, f, w, out, rows):
    # Reporting only, never used as a feature or training filter.
    frame = d.iloc[z["r"]]
    coverage = (
        pd.Series(f["messages"]).groupby([frame.series.to_numpy(), frame.demo.to_numpy()]).transform("sum").to_numpy()
        > 0
    )
    variants = [
        ("team", "base"),
        ("action", "team"),
        ("action", "other"),
        ("steps", "action"),
        ("guns", "action"),
        ("recent", "stale"),
        ("assigned", "base"),
        ("assigned", "action"),
        ("assigned", "peer"),
        ("after", "assigned"),
        ("after", "before"),
        ("after", "rotated"),
        ("team_local", "local"),
        ("wave", "team_local"),
        ("wave", "other_local"),
        ("wave", "personal_steps"),
        ("wave", "personal_guns"),
        ("local", "base"),
        ("wave", "local"),
        ("real", "wave"),
        ("real", "fake"),
        ("real", "local"),
        ("react", "real"),
        ("react", "earlier"),
        ("real", "guns_only"),
        ("real", "steps_only"),
    ]
    for tag, (a, b, truth, p) in out.items():
        r = z["r"][a]
        opt = dict(all=a >= 0)
        if tag == "fire":
            opt["step_coverage"] = coverage[a]
        if tag in ("arrival", "fire", "assist", "early"):
            opt.update(swappable=w["alt"][a, b] != b, obscured=w["view"][a, b, 51] == 0)
        if tag in ("fire", "arrival", "win", "safe"):
            order = np.lexsort((z["j"], z["tick"], z["r"]))
            first = order[np.unique(z["r"][order], return_index=True)[1]]
            opt["first"] = np.isin(a, first)
        for scope, take in opt.items():
            pairs = variants if scope == "all" else variants[-8:] + variants[13:17]
            loss = {k: (v[take] - truth[take]) ** 2 for k, v in p.items()}
            gain = np.column_stack([loss[ref] - loss[key] for key, ref in pairs])
            lo, hi, omit, n = intervals(d, r[take], gain)
            for q, (key, ref) in enumerate(pairs):
                rows.append(
                    dict(
                        task=tag,
                        scope=scope,
                        model=key,
                        ref=ref,
                        n=take.sum(),
                        series=n,
                        rate=truth[take].mean(),
                        estimate=p[key][take].mean(),
                        score=loss[key].mean(),
                        base=loss[ref].mean(),
                        gain=gain[:, q].mean(),
                        low=lo[q],
                        high=hi[q],
                        omit=omit[q],
                    )
                )


def calls(d, z, f, w, l, out, rows):
    for tag, cuts in [("arrival", [0.15, 0.3]), ("fire", [0.3, 0.5]), ("assist", [0.2, 0.35])]:
        a, b, y, p = out[tag]
        lead = (l["first"] if tag == "arrival" else f["first"] if tag == "fire" else f["reply"])[a, b]
        r = z["r"][a]
        for name in ["base", "local", "real", "react"]:
            prob = p[name]
            for cut in cuts:
                ix = np.flatnonzero(prob >= cut)
                order = ix[np.lexsort((-prob[ix], z["tick"][a[ix]], r[ix]))]
                sel = order[np.unique(r[order], return_index=True)[1]]
                if len(sel) < 20:
                    continue
                true = y[sel]
                lo, hi, _, n = intervals(d, r[sel], true[:, None].astype(float))
                rows.append(
                    dict(
                        task=tag,
                        scope="call",
                        model=name,
                        cut=cut,
                        n=len(sel),
                        series=n,
                        rate=true.mean(),
                        estimate=prob[sel].mean(),
                        low=lo[0],
                        high=hi[0],
                        correct=true.sum(),
                        shooter=(f["reply"][a[sel], b[sel]] <= 64).sum(),
                        others=(f["elsewhere"][a[sel], b[sel]] <= 64).sum(),
                        half=(true & (lead[sel] >= 32)).sum(),
                        median=np.median(lead[sel][true]) / 64 if true.any() else np.nan,
                    )
                )
                if name == "real" and tag == "fire" and cut == 0.5:
                    for grp in [true & (lead[sel] >= 32) & (f["reply"][a[sel], b[sel]] <= 64), ~true]:
                        for k in sel[grp][:1]:
                            e = a[k]
                            print(
                                "example",
                                e,
                                (z["tick"][e] - z["start"][e]) / 64,
                                z["i"][e],
                                z["j"][e],
                                b[k],
                                prob[k],
                                p["local"][k],
                                lead[k],
                                f["reply"][e, b[k]],
                                w["signals"][e, b[k], :8],
                            )


def breakdown(d, z, f, out, rows):
    a, b, y, p = out["fire"]
    prior = f["counts"][a, 1, 1, b] > 0
    moving = (f["counts"][a, :, 0, b] > 0).any(1)
    for name, mask in dict(
        silent=~prior & ~moving, shot=prior & ~moving, step=moving & ~prior, both=moving & prior
    ).items():
        if mask.sum() < 25:
            continue
        gap = y[mask] - p["team_local"][mask]
        lo, hi, _, n = intervals(d, z["r"][a[mask]], gap[:, None])
        rows.append(
            dict(
                task="fire",
                scope=name,
                model="residual",
                ref="team_local",
                n=mask.sum(),
                rate=y[mask].mean(),
                estimate=p["team_local"][mask].mean(),
                gain=gap.mean(),
                low=lo[0],
                high=hi[0],
                series=n,
            )
        )
    frame = d.iloc[z["r"]]
    present = pd.Series(f["messages"]).groupby([frame.series.to_numpy(), frame.demo.to_numpy()]).sum()
    rows.append(
        dict(
            task="coverage",
            scope="episode_rounds",
            n=len(present),
            correct=(present > 0).sum(),
            shooter=(f["counts"][np.arange(len(frame)), :, 1, z["i"]].sum(1) > 0).sum(),
            steps=(f["counts"][np.arange(len(frame)), :, 0, z["i"]].sum(1) > 0).sum(),
        )
    )


def main():
    d = development()[0]
    z = load()
    f = cache(d, z)
    w = design(z, f)
    l = labels(z, f, w)
    out = fitall(d, z, f, w, l)
    rows = []
    score(d, z, f, w, out, rows)
    calls(d, z, f, w, l, out, rows)
    breakdown(d, z, f, out, rows)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ripplesound.csv", index=False, float_format="%.10f")
    print(
        table.query("scope=='all' and model=='real' and ref=='local'")[
            ["task", "n", "rate", "score", "gain", "low", "high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
