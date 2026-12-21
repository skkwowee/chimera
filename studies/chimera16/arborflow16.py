"""Forecast an intervention by a third player after an opposing firearm injury.

Sample one latest eligible directed damaging edge A->B from the last
64 ticks at a regular preplant pause. A must live and B needs a living
teammate C. Collapse duplicate damage on an edge at a tick. Exclude
ambiguous latest edges. The original target B may be dead. No selection
on later events or round duration. Compare all such C and both directions
to predict the next opposing firearm damage between A and any C in
ticks 1..192. Separately model the first gun kill on these edges over
the same horizon. Other fights may intervene and exact ties share mass.
A turn, a shot and an open geometric line are cues, not intent.

Static includes current positions, sight and aim, readiness, HP,
gear, recent fire and prior damage. History adds angle relative to
B from the last pose strictly before the hit, recent aim and movement.
Full probes both actors moving at 0.25 and 0.5 seconds with wall
and smoke checks, reverse flips motion, wrong moves tactical features
among eligible C players. Uncued keeps forward probes but omits the
history block and its off-angle interactions. Paths additionally uses
frozen A or frozen C out to 1.5 seconds with torso-only geometric
probes ignoring smoke. Early motion is a linear extrapolation.

Score first directed hits and kills by nine-class Brier. Side merges
all helpers. Help is the binary first event favoring any C. To update
Zephyrblend double, add .15 times the change in predicted net gun kill
probability over static. Hit uses .075 times the change in hit
probability and pool halves the sum. Raw adds .075 times the absolute
signed kill forecast. Clip to feasible win probabilities. Outside these
landmarks Zephyrblend is unchanged. Score both eligible and all pauses.

An alert selects the C with highest first damaging probability against
A. High20 and high40 are fixed thresholds. Top lists are retrospective
matched volumes. Hit_late requires 64 ticks of lead. A trade is a kill
by any teammate within 128 ticks from A killing B on the anchor tick.
Quiet requires no A-C damage and no C discharge in the last second.
Advance is a descriptive count of nominees closing at least 40 units
toward A's frozen position in half a second, restricted to survivors
observable through a linked next pause. All linked outcomes and
replay diagnostics stay out of model inputs and alert selection.
Rows called projected, blocked_first or wide_open require that the full
nominee (or the alert model's nominee in alert rows) currently lacks
a potential view in either direction and has a line at +0.25s.

Each risk model is a pooled conditional logit with no event as reference,
assigning zero to missing helpers. Use existing development refits. The
overlapping panels and fixed-prediction series bootstrap are exploratory.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from larchearly16 import LINK
from tarnearly16 import compare


def anchors(z):
    with np.load(OUT / "popfire-local.npz") as f:
        data = f["events"]
    live = z["live"]
    count = live.reshape(-1, 2, 5).sum(2)
    damage = z["damage"].sum(1)
    row, k, j = np.where((damage > 0) & live[:, :, None])
    eligible = (count[row, j // 5] - live[row, j]) > 0
    selected = []
    # Read only the preceding 64 ticks to select injury anchors.
    for p in np.unique(row[eligible]):
        lo, hi = np.searchsorted(data[:, 0], [z["r"][p], z["r"][p] + 1])
        _, clock, k, j, gun, typ, dmg = data[lo:hi].T
        age = z["tick"][p] - clock
        valid = (k >= 0) & (j >= 0) & (k // 5 != j // 5) & (gun == 1) & (age >= 0) & (age < 64)
        eligible = valid & (typ == 0) & (dmg > 0) & live[p, k] & (count[p, j // 5] > live[p, j])
        last = age[eligible].min()
        pair = np.unique(10 * k[eligible & (age == last)] + j[eligible & (age == last)])
        if len(pair) != 1:
            continue
        a, b = divmod(pair[0], 10)
        fatal = np.any(valid & (typ == 1) & (age == last) & (k == a) & (j == b))
        selected.append((p, a, b, last, int(fatal), lo, hi))
    p, a, b, age, fatal, lo, hi = np.array(selected).T
    # Four fixed candidate slots following B in same-side cyclic order.
    c = 5 * (b // 5)[:, None] + (b[:, None] + np.arange(1, 5)) % 5
    q = np.arange(len(p))
    valid = live[p[:, None], c]
    assert valid.any(1).all() and live[p, a].all() and (damage[p, a, b] > 0).all()
    assert not live[p[fatal > 0], b[fatal > 0]].any()
    # Future outcomes kept separate, labels never determine eligible slots.
    when = np.full((len(p), 2, 2, 4), 999, dtype=np.int16)
    for u in q:
        _, clock, i, j, gun, typ, dmg = data[lo[u] : hi[u]].T
        lag = clock - z["tick"][p[u]]
        later = (lag > 0) & (lag <= 192) & (gun == 1) & (((typ == 0) & (dmg > 0)) | (typ == 1))
        opponent = np.where(i == a[u], j, np.where(j == a[u], i, -1))
        t, idx = np.where(later[:, None] & (opponent[:, None] == c[u]))
        assert valid[u, idx].all()
        np.minimum.at(when[u], (typ[t], (i[t] == a[u]).astype(int), idx), lag[t])
    lead = when.min((2, 3))
    truth = (when == lead[:, :, None, None]) & (when <= 192)
    hist = z["emit"][p]
    pair_def = damage[p[:, None], c, a[:, None]] + damage[p[:, None], a[:, None], c]
    quiet = ~((pair_def > 0) & valid).any(1)
    fired = (hist[:, :, :, 0].sum(1)[q[:, None], c] > 0) & valid
    return dict(
        p=p,
        a=a,
        b=b,
        c=c,
        age=age,
        fatal=fatal.astype(bool),
        valid=valid,
        lead=lead,
        truth=truth / truth.sum((2, 3), keepdims=True).clip(1),
        when=when,
        before=pair_def,
        quiet=quiet,
        still=quiet & ~fired.any(1),
        r=z["row"][p],
    )


def setup():
    with np.load(OUT / "estuarygrid-local.npz") as f:
        z = {k: f[k] for k in ("row", "r", "live", "tick", "x", "line", "emit", "damage", "died", "killer")}
    t = anchors(z)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"], z["row"])
        t["all_r"] = f["r"]
        t["folds"] = {s: (f[s + "_train"], f[s + "_test"]) for s in SPLITS}
    t["design"] = features(z, t)
    return t


def features(z, t):
    p, a, b, c, age, valid = (t[k] for k in ("p", "a", "b", "c", "age", "valid"))
    x = z["x"][p]
    row = np.arange(len(p))
    q = row[:, None]
    r = t["r"]
    live = z["live"][p]
    count = live.reshape(-1, 2, 5).sum(2)
    now = x[:, -1]
    face = degrees(now)
    hp = now[:, :, 5] / 100
    gear = (now[:, :, 7] / 5000).clip(0, 1.25)
    with np.load(OUT / "pastview-local.npz") as f:
        view = f["possible"][r, -1]
        flash = f["flash"][r, -1]
    inv = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    ready = (inv[:, :, 0] >= 4) & (inv[:, :, 1] > 0) & (inv[:, :, 2] == 0) & (flash <= 0)
    # Dimension 1 indicates direction: first C->A, then A->C.
    src = np.stack([c, np.broadcast_to(a[:, None], c.shape)], 1)
    dst = src[:, ::-1]
    h = row[:, None, None]

    def own(v):
        return v[h, src]

    def pair(v):
        return v[h, src, dst]

    def matrix(*values):
        X = np.stack(np.broadcast_arrays(np.ones(src.shape), *values), -1)[..., 1:]
        return np.ascontiguousarray((X * valid[:, None, :, None]).reshape(len(p), 8, -1), dtype=float)

    def channel(v):
        return v[:, None, None]

    def length(v):
        return np.linalg.norm(v, axis=-1)

    def unit(v):
        return v / length(v)[..., None].clip(1)

    angle = pair(np.exp(-face / 20))
    sight = pair(view)
    pick = own(ready)
    role = src == a[:, None, None]
    delta = own(now[:, :, :3])[:, ::-1] - own(now[:, :, :3])
    dist = length(delta)
    near = np.exp(-dist / 800)
    activity = z["emit"][p].sum(1)
    fire = own(activity[:, :, 0] > 0)
    seen = pair(z["damage"][p].sum(1) > 0)
    was_attack = channel(t["fatal"])
    fixed = matrix(
        1,
        role,
        channel(age / 64),
        was_attack,
        was_attack * role,
        own(hp),
        own(hp)[:, ::-1],
        own(gear),
        own(gear)[:, ::-1],
        pick,
        pick[:, ::-1],
        own(count[:, np.arange(10) // 5]) / 5,
        fire,
        seen,
        seen[:, ::-1],
        near,
        near * near,
        angle,
        angle[:, ::-1],
        sight,
        sight[:, ::-1],
        sight * angle,
        sight * angle * pick,
        sight[:, ::-1] * angle[:, ::-1] * pick[:, ::-1],
    )
    # Last available sample strictly before the hit, independent of outcome.
    offsets = np.array([64, 32, 16, 16, 8, 0])
    k = (offsets[None] > age[:, None]).sum(1) - 1
    old = x[row, k]
    assert (old[row, b, 5] > 0).all()
    old_aim = pair(np.exp(-degrees(old) / 20))
    front = unit(old[q, b[:, None], :3] - old[q, a[:, None], :3])
    remote = unit(old[q, c, :3] - old[q, a[:, None], :3])
    spread = ((1 - (front * remote).sum(2)) / 2).clip(0, 1)
    shift = angle - old_aim
    last = own(now[:, :, :3] - x[:, -2, :, :3])
    closing = (last * unit(delta)).sum(-1).clip(-32, 32) / 32
    prev = own(x[:, -2, :, :3] - x[:, -3, :, :3])
    earlier = (prev * unit(delta)).sum(-1).clip(-32, 32) / 32
    hidden = face[q, a[:, None], c] > 45
    first = np.exp(-degrees(old)[row, a, b] / 20)
    tight = np.exp(-length(old[q, b[:, None], :3] - old[q, c, :3]) / 500)
    tactic = matrix(
        spread[:, None],
        spread[:, None] * role,
        hidden[:, None],
        hidden[:, None] * role,
        tight[:, None],
        channel(first),
        old_aim,
        shift,
        shift[:, ::-1],
        own(activity[:, :, 1] > 0),
        closing,
        closing[:, ::-1],
        earlier,
        earlier[:, ::-1],
        closing * angle,
        closing * spread[:, None],
    )

    def project(j):
        v = pair(z["line"][p, j])
        w = pair(z["line"][p, j + 1])
        open_ = np.maximum(v, w)
        acquired = open_ * (~sight)
        return matrix(
            v,
            w,
            acquired,
            open_ * angle,
            open_ * pick * angle,
            open_[:, ::-1],
            (open_ * pick * angle)[:, ::-1],
            open_ * spread[:, None],
            acquired * hidden[:, None],
        )

    forward = project(0)
    backward = project(2)
    # Rotate among surviving candidates on B's side, excluding B.
    dest = np.broadcast_to(np.arange(4), valid.shape).copy()
    for i in range(3, 0, -1):
        alt = (np.arange(4) + i) % 4
        dest = np.where(valid[:, alt], alt, dest)

    def rotate(v):
        idx = (dest[:, None] + 4 * np.arange(2)[None, :, None]).reshape(len(p), 8)
        return v[q, idx] * np.tile(valid, (1, 2))[:, :, None]

    for k, v in dict(angle=hidden, open=(sight.any(1)), new=(pair(z["line"][p, 0]) > 0).any(1)).items():
        t[k] = v & valid
    t["distance"] = dist[:, 0]
    t["hit_loss"] = z["died"][p, a] <= 192
    t["trade"] = t["fatal"] & (z["died"][p, a] + age <= 128) & (z["killer"][p, a] >= 0)
    t["move"] = closing[:, 0]
    # Longer torso-only path probes stop a player on wall contact.
    # Compare C moving and A stationary versus the exact opposite.
    paths = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[r]
    rays = paths[h, 5 * src + dst % 5]

    def independent(reverse):
        vf = rays[:, :, :, reverse, :, :2, :2]
        base = vf[:, :, :, 0, 0, 0]
        ca = vf[..., 1, 0]
        ac = vf[..., 0, 1]
        ally = np.where(role[..., None], ac, ca)
        attack = np.where(role[..., None], ca, ac)

        def block(v):
            first = v[:, :, :, 0]
            next_ = v[:, :, :, 1:].any(3)
            return matrix(
                first,
                next_,
                ~base * first,
                ~base * next_,
                first * angle * pick,
                next_ * angle,
                first[:, ::-1],
                next_[:, ::-1],
            )

        if reverse == 0:
            t["helper_line"] = ally[:, :, :, 0].any(1) & valid
            t["attack_line"] = attack[:, :, :, 0].any(1) & valid
        return block(ally), block(attack)

    helper, attack = independent(0)
    away, back = independent(1)
    short = np.dstack([fixed, tactic, forward])
    return dict(
        static=fixed,
        history=np.dstack([fixed, tactic]),
        full=short,
        reverse=np.dstack([fixed, tactic, backward]),
        wrong=np.dstack([fixed, rotate(tactic), rotate(forward)]),
        helper=np.dstack([short, helper]),
        attacker=np.dstack([short, attack]),
        paths=np.dstack([short, helper, attack]),
        past=np.dstack([short, away, back]),
        uncued=np.dstack([fixed, forward[:, :, :7]]),
    )


def prob(x, w):
    logit = x @ w
    e = np.where(x[:, :, 0] > 0, np.exp(logit.clip(-60, 60)), 0.0)
    return e / (1 + e.sum(1, keepdims=True))


def train(x, y):
    n, m, d = x.shape
    flat = x.reshape(-1, d)
    # No free intercept for absent candidates. Penalize other terms
    # uniformly at fixed physical feature scales.
    lam = np.full(d, 5.0)
    lam[0] = 0.001
    target = flat.T @ y.ravel()
    w = np.zeros(d)
    w[0] = -2.0
    for _ in range(22):
        p = prob(x, w)
        total = np.einsum("ij,ijk->ik", p, x)
        grad = total.sum(0) - target + lam * w
        hessian = flat.T @ (flat * p.reshape(-1, 1)) - total.T @ total
        hessian.flat[:: d + 1] += lam
        v = np.linalg.solve(hessian, grad)
        w -= v / max(1, np.max(abs(v)) / 2.0)
        if abs(v).max() < 1.0e-6:
            return w
    raise RuntimeError("logit did not converge")


def predict(t, s):
    p = t["p"]
    train_mask, test_mask = t["folds"][s]
    eligible = test_mask.any(0)[p]
    y = t["truth"].reshape(len(p), 2, 8)
    bank = {}
    for name, x in t["design"].items():
        prediction = np.zeros_like(y)
        for a, b in zip(train_mask, test_mask, strict=True):
            tr, te = a[p], b[p]
            if not te.any():
                continue
            assert not (tr & te).any()
            xx = x[tr]
            for k in range(2):
                w = train(xx, y[tr, k])
                prediction[te, k] = prob(x[te], w)
        prediction = prediction.reshape(-1, 2, 2, 4)
        assert np.all(prediction[eligible].sum(3) > 0)
        assert np.all(prediction.sum((2, 3)) < 1)
        assert np.all((prediction * (~t["valid"][:, None, None])).sum() == 0)
        bank[name] = prediction[eligible]
    return eligible, bank


def contrast(frame, rows, s, t, idx, bank):
    y = t["truth"][idx]
    h = frame.iloc[t["r"][idx]].reset_index(drop=True)
    coarse = y.sum(3)
    labels = {}
    for key, p in bank.items():
        loss = (p - y) ** 2
        rest = (p.sum((2, 3)) - y.sum((2, 3))) ** 2
        fine = loss.sum((2, 3)) + rest
        side = ((p.sum(3) - coarse) ** 2).sum(2) + rest
        risk = (coarse[:, :, 0] - p[:, :, 0].sum(2)) ** 2
        labels[key] = dict(
            hit=fine[:, 0],
            kill=fine[:, 1],
            hit_side=side[:, 0],
            kill_side=side[:, 1],
            help_hit=risk[:, 0],
            help_kill=risk[:, 1],
        )
    tests = [(a, "full") for a in ("static", "history", "wrong", "reverse", "uncued")]
    tests += [("full", a) for a in ("helper", "attacker", "paths")]
    tests += [(a, "paths") for a in ("static", "past", "helper", "attacker")]
    compare(rows, s, "clock", "duel", h, labels, tests, np.ones(len(h), bool))


def value(frame, rows, s, t, eligible, bank):
    p = t["p"][eligible]
    ix = t["folds"][s][1].any(0)
    r = t["all_r"][ix]
    h = frame.iloc[r].reset_index(drop=True)
    y = h.win.to_numpy()
    i = np.searchsorted(r, t["all_r"][p])
    np.testing.assert_array_equal(r[i], t["r"][eligible])
    direction = np.where(t["a"][eligible] < 5, 1, -1)

    def net(v):
        q = v.sum(3)
        return (q[:, :, 1] - q[:, :, 0]) * direction[:, None]

    state = {k: net(v) for k, v in bank.items()}
    odds = {}
    for policy in ("clock", "review"):
        with np.load(OUT / f"zephyrblend-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            base = f["double"]
        with np.load(OUT / f"zephyrflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            outcome = f["yarn"] @ LINK
        forecast = dict(double=base)

        # Transfer only the change in the probability of a damaging
        # shot or kill, valuing net kill risk at 15 percentage points.
        def add(key, delta, base=base, outcome=outcome, forecast=forecast):
            v = base.copy()
            v[i] = (base[i] + delta).clip(outcome[i, 3], 1 - outcome[i, 2])
            forecast[key] = v

        for target in ("full", "paths", "reverse", "wrong", "history", "uncued"):
            x = state[target] - state["static"]
            add(target, 0.15 * x[:, 1])
            add(target + "_hit", 0.075 * x[:, 0])
            add(target + "_pool", 0.075 * (x[:, 1] + 0.5 * x[:, 0]))
        add("inverse", -0.15 * (state["full"] - state["static"])[:, 1])
        add("raw", 0.075 * state["full"][:, 1])
        scores = {k: dict(win=(v - y) ** 2) for k, v in forecast.items()}
        tests = [("double", k) for k in forecast if k != "double"]
        tests += [(k, "full") for k in ("reverse", "wrong", "inverse", "uncued", "paths")]
        chosen = np.zeros(len(h), bool)
        chosen[i] = True
        for label, mask in dict(all=r >= 0, duel=chosen).items():
            compare(rows, s, policy, label, h, scores, tests, mask)
        odds[policy] = forecast["full"]
        if policy == "clock":
            odds["base"] = base[i]
    return r, odds


def reactions(d, h, t):
    # Descriptive movement is available only with a later same-round
    # sample. This branch never enters either training or alert selection.
    r = t["r"]
    n = np.minimum(r + 1, len(d) - 1)
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    seconds = d.seconds.to_numpy()
    linked = (group[r] == group[n]) & ((seconds[n] - seconds[r]) == 5)
    np.testing.assert_allclose(h[n[linked], 6, :, :6], h[r[linked], -1, :, :6])
    c = t["c"]
    pose = h[r[:, None], -1, c, :3]
    offset = h[r, -1, t["a"], :3][:, None] - pose
    shift = h[n[:, None], 7, c, :3] - pose
    m = (shift * offset).sum(2) / np.linalg.norm(offset, axis=2).clip(1)
    t["linked"] = linked[:, None] & (h[n[:, None], 7, c, 5] > 0) & t["valid"]
    t["closing"] = m >= 40


def check(d, rows, s, t, idx, bank, win):
    n = idx.sum()
    i = np.arange(n)
    frame = d.iloc[t["r"][idx]].reset_index(drop=True)
    a = t["a"][idx]
    fatal = t["fatal"][idx]
    truth = t["truth"][idx]
    # Reverse to the side of B and C, preserving probability semantics.
    counter = frame.win.to_numpy() == (a >= 5)
    old = win["base"]
    prior = np.where(a >= 5, old, 1 - old)
    for name in ("static", "full", "reverse", "paths"):
        pred = bank[name]
        who = pred[:, 0, 0].argmax(1)
        assert t["valid"][idx][i, who].all()
        probability = pred[i, 0, 0, who]
        result = truth[i, 0, 0, who]
        killed = truth[i, 1, 0, who]
        late = result * (t["lead"][idx, 0] >= 64)

        def featured(k, who=who):
            return t[k][idx][i, who]

        unseen = ~featured("open")
        opened = unseen & featured("new")
        outside = featured("angle")
        eligible = np.ones(n, bool)

        def top(k, probability=probability):
            return np.argsort(np.argsort(-probability, kind="stable"), kind="stable") < k

        rows_for = dict(
            all=eligible,
            high20=probability >= 0.2,
            high40=probability >= 0.4,
            top100=top(100),
            top200=top(200),
            fall=fatal,
            risk=fatal & (probability >= 0.2),
            quiet20=t["still"][idx] & (probability >= 0.2),
        )
        if name == "full":
            rows_for.update(
                low=probability < 0.1,
                nonfatal=~fatal,
                open=~unseen,
                blocked=unseen,
                blocked_first=opened,
                blocked_rest=unseen & ~opened,
                helper_only=unseen & featured("helper_line") & ~featured("attack_line"),
                attack_only=unseen & featured("attack_line") & ~featured("helper_line"),
                outside=outside,
                inside=~outside,
                wide_open=outside & opened,
                advances=featured("move") > 0.25,
                waiting=featured("move") <= 0.25,
                quiet=t["still"][idx],
                fresh=t["quiet"][idx],
            )
        for scope, k in rows_for.items():
            if not k.any():
                continue
            sub = frame.iloc[k]
            linked = k & featured("linked")
            trades = k & fatal
            rows.append(
                dict(
                    split=s,
                    policy="clock",
                    scope=scope,
                    task="alert",
                    ref="observed",
                    model=name,
                    n=k.sum(),
                    series_n=sub.series.nunique(),
                    call=probability[k].mean(),
                    first_hit=result[k].sum(),
                    hit_rate=result[k].mean(),
                    hit_late=late[k].sum(),
                    false_call=(1 - result[k]).sum(),
                    first_kill=killed[k].sum(),
                    kill_rate=killed[k].mean(),
                    kill_call=pred[i, 1, 0, who][k].mean(),
                    attacker_first=truth[i, 0, 1, who][k].sum(),
                    alive_A=1 - t["hit_loss"][idx][k].mean(),
                    fatal=trades.sum(),
                    trade=t["trade"][idx][trades].sum(),
                    later_pose=linked.sum(),
                    advance=featured("closing")[linked].sum(),
                    win_C=counter[k].mean(),
                    forecast_C=prior[k].mean(),
                )
            )
    # Proper scores for naming the helper and checking any support
    # opportunity separately. Use the same rows in every comparison.
    tests = [("static", "full"), ("reverse", "full"), ("wrong", "full"), ("uncued", "full")]
    v = bank["full"]
    nominee = v[:, 0, 0].argmax(1)
    blocked = ~t["open"][idx][i, nominee]
    new = blocked & t["new"][idx][i, nominee]
    for label, mask in dict(
        fatal=fatal, nonfatal=~fatal, quiet=t["still"][idx], unseen=blocked, projected=new, first=t["quiet"][idx]
    ).items():
        if mask.sum() < 20:
            continue
        scores = {}
        for key in ("static", "full", "reverse", "wrong", "uncued"):
            x = bank[key]
            p = x[:, :, 0].sum(2)
            obs = truth[:, :, 0].sum(2)
            loss = ((x - truth) ** 2).sum((2, 3)) + (x.sum((2, 3)) - truth.sum((2, 3))) ** 2
            scores[key] = dict(
                hit=loss[:, 0],
                kill=loss[:, 1],
                help_hit=(p[:, 0] - obs[:, 0]) ** 2,
                help_kill=(p[:, 1] - obs[:, 1]) ** 2,
            )
        compare(rows, s, "clock", label, frame, scores, tests, mask)


def main():
    t = setup()
    d, h = development()[:2]
    reactions(d, h, t)
    rows = []
    for s in SPLITS:
        e, bank = predict(t, s)
        contrast(d, rows, s, t, e, bank)
        r, win = value(d, rows, s, t, e, bank)
        check(d, rows, s, t, e, bank, win)
        np.savez(
            OUT / f"arborflow-{s}-local.npz",
            r=r,
            **win,
            episode=t["r"][e],
            a=t["a"][e],
            b=t["b"][e],
            c=t["c"][e],
            valid=t["valid"][e],
            age=t["age"][e],
            fatal=t["fatal"][e],
            when=t["when"][e],
            open=t["open"][e],
            project=t["new"][e],
            quiet=t["still"][e],
            **bank,
        )
        df = pd.DataFrame(rows)
        print(s, e.sum(), flush=True)
    df.to_csv(OUT / "arborflow.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
