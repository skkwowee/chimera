"""Viburnum. Who trades a wound finisher or falls to the same attacker?

Development only. Primary fixed before scoring: strict summed Brier for
ten possible helper slots by two roles, plus a null state. Compare
Coupled to Independent with identical event, helper and role marginals.
Score all 13,875 Salal injuries at the end of impact. Require an opposing
gun kill of this victim by the observed attacker within 0..64 ticks,
including an immediate death. After the kill, consider the first opposing
gun kill between the attacker and any other victim teammate alive at
impact within another 128 ticks. The response must be +64..192 ticks
after the original injury. A teammate killing the attacker is Trade.
The attacker killing that teammate is Repeat. Ties, earlier responses,
absences and non-finishes are null. Unrelated kills do not reset this
clock. Each impact is an opportunity. Windows may overlap.

At the impact tick a fatality is already known. Otherwise estimate
completion by +64, then conditional early risk and delayed response.
Estimate helper identity conditional on a delayed response and separately
Trade probability. Independent multiplies those probabilities. Coupled
uses a fitted candidate-specific logistic model for trade conditional
on helper. Shift all its logits by a common offset to recover the original
Trade marginal without changing helper probabilities. No held completion,
response, duration, active helper or direction enters a forecast.

The role model is trained on observed trade and repeat cases, and the
helper model uses softmax over teammates living at impact. Maximum
entropy at these marginals corresponds to Independent. The alternative
candidate scores use resources and spacing alone, then Current geometry,
then all reachable pair geometry in Coupled. Wrong rotates these scores
within the eligible teammates. No_route_identity removes projected terms
only from the helper model. Free fits direction against pooled team and
candidate information with no prescribed role marginal. Regularization
is 80 except 120 in Free. Direct replaces occurrence hazards with one
logistic fit. Timed additionally averages two sequence hazards over
completion times 0, 1..16, 17..32 and 33..64 from training examples.
One death at impact lacks a firearm death flag although the damage is
a gun event. Keep it as a known non-finish. Only Coupled vs Independent
on all clocks is primary. Everything else is exploratory.

Named includes null. Conditional scores observed delayed exchanges only.
Accuracy concerns those cases in both rows. Direction reveals the actual
helper, as a diagnostic. Call chooses the top helper and direction at the
first qualifying clock per round. Same uses the same injury for competing
models under a shared Direct or Coupled threshold. Volume sets a separate
threshold per model from held round peaks, a retrospective comparison.
Camera only requires the right helper. Lead is in seconds on hits.

Outside asks whether a second opponent kills the top projected teammate
before any response and no later than 128 ticks after completion. Count
only cases with a qualifying finish. Death of that teammate may precede
completion. Fit each teammate conditional on that finish, multiply by its
forecast probability and score only the held choice. Compare the original
fight to adding contacts from other opponents, or swapping those cues for
a different available teammate. Outside in call rows overlaps errors.
It cannot establish that a trade would otherwise have happened. Pressure
bins report actual and expected losses of the selected teammate, as well
as actual and expected delayed participation in either role.

Current health, equipment, aim lines and firearm messages use observations
through the impact tick. Directed reachable openings use the same map,
smoke and pose proxies as Ulmus. They cannot establish attention, intent,
walkability or any causal result. All logistic and variable-choice models
use training-only scaling and clipping at six standard deviations. Strict
holds out map, event and teams. Other panels overlap. Intervals resample
whole series with forecasts fixed. Positive gain lowers loss.
"""

import numpy as np
import pandas as pd
from quincecue16 import odds
from redbudcue16 import identity
from salalcue16 import OUT, read
from scipy.special import expit, logit
from teakcue16 import stats
from ulmuscue16 import outcomes, probe


def labels(z):
    with np.load(OUT / "popfire-local.npz") as f:
        records = f["events"]
    a, b = records[:, 2:4].T
    t = records[(records[:, 5] == 1) & (records[:, 4] == 1) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)]
    n = len(z["i"])
    finish = np.full(n, 193)
    when = np.full(n, 193)
    who = np.full(n, -1)
    trade = np.zeros(n, bool)
    removed = np.full(n, 193)
    rivals = np.zeros((n, 10), bool)
    for q, (r, tick, i, j) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        start, end = np.searchsorted(t[:, 0], [r, r + 1])
        at, src, dst = t[start:end, 1:4].T
        dt = at - tick
        phase = (dt >= 0) & (dt <= 64) & (src == i) & (dst == j)
        if not phase.any():
            continue
        f = dt[phase].item()
        finish[q] = f
        after = (dt > f) & (dt <= f + 128)
        answer = (dst == i) & z["ally"][q, src]
        repeat = (src == i) & z["ally"][q, dst]
        first = dt[after & (answer | repeat)].min(initial=193)
        when[q] = first
        other = (dt > 0) & (dt <= f + 128) & (src != i) & z["ally"][q, dst] & (dt < first)
        rivals[q, dst[other]] = True
        removed[q] = dt[other].min(initial=193)
        decide = after & (answer | repeat) & (dt == first)
        if decide.sum() == 1:
            trade[q] = answer[decide].item()
            who[q] = src[decide].item() if trade[q] else dst[decide].item()
    assert ((finish == 0) <= z["died"]).all()
    print("fatal without firearm death flag", int((z["died"] & (finish != 0)).sum()), flush=True)
    eligible = (who >= 0) & (when >= 64)
    ok = z["ally"]
    assert ok[eligible, who[eligible]].all()
    z.update(
        complete=finish <= 64,
        finish=finish,
        at=when,
        outcome=who,
        yes=eligible,
        trade=trade,
        ok=ok,
        rival=rivals,
        removed=removed,
    )
    print(
        "finish",
        (finish <= 64).sum(),
        "early",
        (when < 64).sum(),
        "trade",
        (eligible & trade).sum(),
        "repeat",
        (eligible & ~trade).sum(),
        flush=True,
    )


def design(z):
    x = z["x"][:, -1]
    n = len(x)
    row = np.arange(n)
    i, j = z["i"], z["j"]
    slots = np.arange(10)
    ok = z["ok"]
    g = z["geom"]
    speed = np.linalg.norm(z["move"], axis=2)
    close = np.exp(-np.linalg.norm(x[:, :, :3] - x[row, j, None, :3], axis=2) / 400)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    hp = x[:, :, 5] / 100
    kit = x[:, :, 7] / 4500

    def peak(v):
        return (v * ok).max(1)

    def total(v):
        return (v * ok).sum(1)

    out = g[row, :, i]
    inc = g[row, i]
    other = slots != i[:, None]
    exposed = (g[:, :, :, 2] * other[:, :, None]).max(1)
    potential = (g[:, :, :, 5] * other[:, :, None]).max(1)
    diverted = (g[:, :, :, 6] * other[:, None, :]).max(2)
    activity = (g[:, :, :, 6] * other[:, :, None]).max(1)
    fire = z["prior"][:, :, 0]
    pair = g[row, i, j]
    rev = g[row, j, i]
    a = x[row, i]
    b = x[row, j]
    state = np.c_[
        i < 5,
        z["died"],
        z["dmg"],
        z["frame"].seconds,
        ok.sum(1),
        z["live"].sum(1),
        a[:, [5, 6, 7, 8, 9, 10, 11, 14]],
        b[:, [5, 6, 7, 8]],
        speed[row, i],
        speed[row, j],
        pair[:, [0, 1, 2, 3, 5]],
        rev[:, [0, 1, 2, 5]],
        total(hp),
        total(kit),
        total(ready),
        total(fire),
    ]
    basis = np.stack(
        [
            close,
            hp,
            kit,
            speed,
            ready,
            x[:, :, 9],
            x[:, :, 14],
            fire,
            z["prior"][:, :, 2],
            z["prior"][:, :, 3],
            close * ready,
        ],
        axis=2,
    )
    pose = np.concatenate([basis, out[:, :, :4], inc[:, :, :3], exposed[:, :, None]], axis=2)
    route = np.stack(
        [
            out[:, :, 5],
            inc[:, :, 5],
            out[:, :, 6],
            inc[:, :, 6],
            out[:, :, 4],
            inc[:, :, 4],
            out[:, :, 7],
            inc[:, :, 7],
            out[:, :, 5] * ready,
            close * out[:, :, 5],
            activity,
            potential,
            diverted,
        ],
        2,
    )
    actor = np.concatenate([pose, route], axis=2)
    contact = np.c_[
        state,
        peak(close),
        total(close),
        peak(out[:, :, 0]),
        peak(out[:, :, 1]),
        peak(out[:, :, 2]),
        peak(inc[:, :, 2]),
        peak(out[:, :, 3]),
    ]
    team = np.c_[
        contact,
        peak(out[:, :, 5]),
        total(out[:, :, 5]),
        peak(inc[:, :, 5]),
        peak(out[:, :, 6]),
        peak(inc[:, :, 6]),
        peak(out[:, :, 7]),
        peak(inc[:, :, 7]),
        peak(route[:, :, 8]),
        peak(activity),
        peak(exposed),
        peak(close * hp),
    ]
    peer = np.tile(slots, (n, 1))
    for count in range(2, 5):
        r, s = np.where(ok & (ok.sum(1)[:, None] == count))
        peer[r, s] = np.roll(s.reshape(-1, count), 1, axis=1).ravel()
    z["peer"] = peer
    z["blocked"] = peak(out[:, :, 0]) == 0
    z["close"] = close
    return team.astype(float), dict(
        resource=basis.astype(float), current=pose.astype(float), coupled=actor.astype(float)
    )


def interaction(train, held, candidates, z):
    # Learn only on the helper who actually participated in a training
    # event. At prediction price every possible living helper separately.
    a = np.flatnonzero(train & z["yes"])
    b, w = np.where(z["ok"] & held[:, None])
    mat = np.vstack([candidates[a, z["outcome"][a]], candidates[b, w]])
    keep = np.arange(len(mat)) < len(a)
    y = np.r_[z["trade"][a], np.zeros(len(b), bool)]
    p = odds(mat, keep, ~keep, y, penalty=80)
    score = np.zeros_like(z["ok"], float)
    score[b, w] = logit(p.clip(1e-10, 1 - 1e-10))
    return score[held]


def couple(weight, role, score):
    # Monotone bisection for a common logit shift for each episode.
    left = np.full(len(role), -70.0)
    right = -left
    for _ in range(48):
        c = 0.5 * (left + right)
        v = expit(score + c[:, None])
        high = (v * weight).sum(1) > role
        left = np.where(high, left, c)
        right = np.where(high, c, right)
    joint = np.c_[weight * v, weight * (1 - v)]
    np.testing.assert_allclose(joint[:, :10].sum(1), role, atol=1e-10)
    np.testing.assert_allclose(joint[:, :10] + joint[:, 10:], weight, atol=1e-10)
    return joint


def fit(z, x, mat, split):
    train, held = z["folds"][split]
    test = held.any(0)
    n = len(test)
    yes = z["yes"]
    early = z["at"] < 64
    finish = z["complete"]
    fatal = z["died"]
    mass = np.zeros(n)
    slot = np.zeros((n, 10))
    role = np.zeros(n)
    scores = {k: np.zeros((n, 10)) for k in mat}
    completion = np.zeros(n)
    direct = np.zeros(n)
    free = np.zeros_like(slot)
    phase = np.zeros(n)
    base_slot = np.zeros_like(slot)
    for a, b in zip(train, held, strict=True):
        if not b.any():
            continue
        live = b & ~fatal
        first = (z["finish"] == 0).astype(float)
        if live.any():
            first[live] = odds(x, a & ~fatal, live, finish)
        completion[b] = first[b]
        soon = odds(x, a & finish, b, early)
        later = odds(x, a & finish & ~early, b, yes)
        mass[b] = first[b] * (1 - soon) * later
        direct[b] = odds(x, a, b, yes)
        role[b] = odds(x, a & yes, b, z["trade"])
        slot[b] = identity(mat["coupled"], a, b, z)
        free[b] = direction(z, x, mat["coupled"], a, b)
        base_slot[b] = identity(mat["current"], a, b, z)
        phase[b] = timed(z, x, a, b, first, early)
        for k, v in mat.items():
            scores[k][b] = interaction(a, b, v, z)
    scores["wrong"] = scores["coupled"][np.arange(n)[:, None], z["peer"]]
    scores["independent"] = np.zeros_like(slot)
    joint = {}
    for name, q in scores.items():
        b = np.zeros((n, 20))
        b[test] = couple(slot[test], role[test], q[test])
        joint[name] = b
    joint["free"] = np.c_[slot * free, slot * (1 - free)]
    old = np.zeros_like(joint["coupled"])
    old[test] = couple(base_slot[test], role[test], scores["coupled"][test])
    joint["no_route_identity"] = old
    return test, joint, mass, direct, phase, completion


def direction(z, x, c, train, held):
    k = np.flatnonzero(train & z["yes"])
    q, j = np.where(z["ok"] & held[:, None])
    pair = np.vstack([c[k, z["outcome"][k]], c[q, j]])
    state = np.vstack([x[k], x[q]])
    keep = np.arange(len(pair)) < len(k)
    label = np.r_[z["trade"][k], np.zeros(len(q), bool)]
    p = odds(np.c_[state, pair], keep, ~keep, label, penalty=120)
    score = np.zeros_like(z["ok"], float)
    score[q, j] = p
    return score[held]


def timed(z, x, train, held, first, early):
    # Finish timing influences the available window. Fit a timing hazard
    # given completion; hypothetical onsets for held rows only.
    known = z["died"]
    paid = z["complete"]
    time = z["finish"]
    soon = (time > 0) & (time <= 16)
    middle = (time > 16) & (time <= 32)
    incoming = train & paid & ~known
    fast = odds(x, incoming, held, soon)
    center = odds(x, incoming & ~soon, held, middle)
    weights = np.c_[
        known[held], (1 - known[held])[:, None] * np.c_[fast, (1 - fast) * center, (1 - fast) * (1 - center)]
    ]

    def by_bin(mask, y):
        a = np.flatnonzero(mask)
        b = np.flatnonzero(held)
        hist = np.eye(4)[np.searchsorted([0, 16, 32], time[a])]
        rows = np.r_[np.c_[x[a], hist], np.c_[np.repeat(x[b], 4, axis=0), np.tile(np.eye(4), (len(b), 1))]]
        valid = np.arange(len(rows)) < len(a)
        tags = np.r_[y[a], np.zeros(4 * len(b), bool)]
        return odds(rows, valid, ~valid, tags).reshape(-1, 4)

    opening = by_bin(train & paid, early)
    response = by_bin(train & paid & ~early, z["yes"])
    return first[held] * ((1 - opening) * response * weights).sum(1)


def calls(rows, z, split, m, joint, mass, direct, phase):
    y = z["yes"]
    actor = z["outcome"]
    correct = actor + 10 * (~z["trade"])
    frame = z["frame"]
    g = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    bank = {name: joint[name] * mass[:, None] for name in ("coupled", "independent", "free")}
    bank["direct"] = joint["coupled"] * direct[:, None]
    bank["timed"] = joint["coupled"] * phase[:, None]

    def first(v, threshold):
        k = np.flatnonzero(m & (v >= threshold))
        ids = k[np.lexsort((z["j"][k], z["i"][k], -v[k], z["tick"][k], g[k]))]
        return ids[np.unique(g[ids], return_index=True)[1]]

    def report(scope, name, threshold, k):
        if not len(k):
            return
        p = bank[name]
        selected = p.argmax(1)
        match = y & (correct == selected)
        ally = selected % 10
        role = selected < 10
        wrong_actor = y & (actor != ally)
        wrong_role = y & (actor == ally) & (role != z["trade"])
        rival = z["rival"][np.arange(len(y)), ally]
        good = k[match[k]]
        lead = z["at"][good]
        rows.append(
            dict(
                task="call",
                split=split,
                scope=scope,
                model=name,
                threshold=threshold,
                n=len(k),
                events=len(good),
                rate=match[k].mean(),
                forecast=p.max(1)[k].mean(),
                lead=np.median(lead) / 64 if len(lead) else np.nan,
                trade=z["trade"][good].sum(),
                two_seconds=(lead >= 128).sum(),
                fatal=z["died"][good].sum(),
                no_finish=(~z["complete"][k]).sum(),
                early=(z["at"][k] < 64).sum(),
                absent=(z["complete"][k] & (z["at"][k] > 192)).sum(),
                wrong=wrong_actor[k].sum(),
                reversed=wrong_role[k].sum(),
                outside=rival[k].sum(),
            )
        )
        if split == "strict" and threshold == 0.10 and scope == "first" and name == "coupled":
            for h in k[np.argsort(-p.max(1)[k])][:8]:
                print(
                    "alert",
                    z["r"][h],
                    z["tick"][h],
                    z["i"][h],
                    z["j"][h],
                    round(p[h].max(), 4),
                    selected[h],
                    z["finish"][h],
                    z["at"][h],
                    correct[h] if y[h] else -1,
                    flush=True,
                )

    for name, p in bank.items():
        top = p.max(1)
        for level in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30] if split == "strict" else [0.10]:
            report("first", name, level, first(top, level))
            if split == "strict":
                matched = np.maximum(bank["direct"].max(1), bank["coupled"].max(1))
                report("same", name, level, first(matched, level))
        if split == "strict":
            peaks = np.zeros(g.max() + 1)
            np.maximum.at(peaks, g[m], top[m])
            for size in (100, 250, 500):
                level = np.sort(peaks)[-size]
                report("volume" + str(size), name, level, first(top, level))
            for j in range(7):
                idx = m & (top >= j * 0.05)
                if j < 6:
                    idx &= top < (j + 1) * 0.05
                if idx.any():
                    good = (p.argmax(1) == correct) & y
                    rows.append(
                        dict(
                            task="calibration",
                            scope="all",
                            split=split,
                            threshold=j * 0.05,
                            model=name,
                            n=idx.sum(),
                            events=good[idx].sum(),
                            rate=good[idx].mean(),
                            forecast=top[idx].mean(),
                        )
                    )


def outside(z, x, split, m, joint, mass, completion, rows):
    # Fit all eligible teammates on their own clocks. The held choice
    # only indexes forecasts, it never selects training examples.
    grouped = z["frame"].groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    c = z["x"][:, -1]
    g = z["geom"]
    u, w = np.where(z["ok"])
    row = np.arange(len(m))
    helper = joint["coupled"][:, :10] + joint["coupled"][:, 10:]
    choose = helper.argmax(1)
    selected = helper.max(1) * mass
    observed = z["rival"][row, choose]
    played = z["yes"] & (z["outcome"] == choose)
    assert not (observed & played).any()
    # Hold local geometry constant when probing the other opponents.
    local = np.c_[
        x[u, :12], z["close"][u, w], c[u, w, 5:10], z["prior"][u, w], g[u, w, z["i"][u], :7], g[u, z["i"][u], w, :7]
    ]

    def extra(peer):
        alter = peer[:, None]
        other = np.arange(10) != z["i"][u, None]
        forward = g[u[:, None], alter, np.arange(10)]
        back = g[u[:, None], np.arange(10), alter]
        return np.column_stack([(v[:, :, k] * other).max(1) for v in (forward, back) for k in (0, 1, 2, 3, 4, 5, 6)])

    current = extra(w)
    pose = current[:, [0, 1, 2, 3, 7, 8, 9, 10]]
    cases = {"local": local, "sight": np.c_[local, pose], "pressure": np.c_[local, current]}
    if split == "strict":
        cases["swap"] = np.c_[local, extra(z["peer"][u, w])]
    bank = {}
    active = (w == choose[u]) & m[u]
    assert np.count_nonzero(active) == m.sum()
    for key, mat in cases.items():
        p = np.zeros(len(m))
        for train, held in zip(*z["folds"][split], strict=True):
            a = train[u] & z["complete"][u]
            b = held[u] & active
            if b.any():
                p[u[b]] = completion[u[b]] * odds(mat, a, b, z["rival"][u, w])
        bank[key] = p
    for name, ref in bank.items():
        if name == "pressure":
            continue
        a = (ref[m] - observed[m]) ** 2
        b = (bank["pressure"][m] - observed[m]) ** 2
        rows.append(
            dict(
                task="outside",
                scope="selected",
                split=split,
                ref=name,
                model="pressure",
                n=m.sum(),
                events=observed[m].sum(),
                rate=observed[m].mean(),
                forecast=bank["pressure"][m].mean(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                **stats(z["frame"].iloc[m], a - b),
            )
        )
    for name, h in [
        ("route", helper),
        ("base", joint["no_route_identity"][:, :10] + joint["no_route_identity"][:, 10:]),
    ]:
        correct = z["yes"] & (z["outcome"] == h.argmax(1))
        p = h.max(1) * mass
        for level in [0.10, 0.15, 0.20, 0.25, 0.30] if split == "strict" else [0.20]:
            k = np.flatnonzero(m & (p >= level))
            if not len(k):
                continue
            q = k[np.lexsort((z["j"][k], z["i"][k], -p[k], z["tick"][k], grouped[k]))]
            ix = q[np.unique(grouped[q], return_index=True)[1]]
            good = ix[correct[ix]]
            rows.append(
                dict(
                    task="camera",
                    scope="first",
                    split=split,
                    model=name,
                    threshold=level,
                    n=len(ix),
                    events=len(good),
                    rate=correct[ix].mean(),
                    forecast=p[ix].mean(),
                    lead=np.median(z["at"][good]) / 64 if len(good) else np.nan,
                    trade=z["trade"][good].sum(),
                    two_seconds=(z["at"][good] >= 128).sum(),
                    outside=z["rival"][ix, h.argmax(1)[ix]].sum(),
                )
            )
    if split == "strict":
        for tag, mask in [("all", m), ("high", selected >= 0.15)]:
            for lo, hi in [(0, 0.025), (0.025, 0.05), (0.05, 0.10), (0.10, 0.2), (0.2, 1.01)]:
                j = m & mask & (bank["pressure"] >= lo) & (bank["pressure"] < hi)
                if j.any():
                    rows.append(
                        dict(
                            task="pressure",
                            scope=tag,
                            split=split,
                            model="pressure",
                            threshold=lo,
                            n=j.sum(),
                            events=observed[j].sum(),
                            rate=observed[j].mean(),
                            forecast=bank["pressure"][j].mean(),
                            replied=played[j].sum(),
                            reply_forecast=selected[j].mean(),
                        )
                    )


def evaluate(rows, z, split, m, joint, mass, direct, phase):
    d = z["frame"]
    y = z["yes"]
    actual = z["outcome"] + 10 * (~z["trade"])
    target = np.eye(21)[np.where(y, actual, 20)]

    def pack(q):
        return np.c_[q, 1 - q.sum(1)]

    def compare(task, tag, scope, idx, a, b):
        if not idx.any():
            return
        obs = target[idx]
        u = pack(a[idx])
        v = pack(b[idx])
        base = ((u - obs) ** 2).sum(1)
        loss = ((v - obs) ** 2).sum(1)
        old = -(obs * np.log(u.clip(min=1e-12))).sum(1)
        new = -(obs * np.log(v.clip(min=1e-12))).sum(1)
        obs = obs[:, :20]
        col = np.arange(len(obs))
        hit = obs[col, v[:, :20].argmax(1)]
        ref = obs[col, u[:, :20].argmax(1)]
        count = obs.sum()
        rows.append(
            dict(
                task=task,
                scope=scope,
                split=split,
                model="coupled",
                ref=tag,
                n=idx.sum(),
                events=count,
                base=base.mean(),
                score=loss.mean(),
                gain=(base - loss).mean(),
                ref_nll=old.mean(),
                nll=new.mean(),
                ref_accuracy=ref.sum() / count,
                accuracy=hit.sum() / count,
                **stats(d.iloc[idx], base - loss),
            )
        )
        if scope == "all":
            rows.append(
                dict(
                    task=task + "_log",
                    scope=scope,
                    split=split,
                    model="coupled",
                    ref=tag,
                    n=idx.sum(),
                    events=count,
                    base=old.mean(),
                    score=new.mean(),
                    gain=(old - new).mean(),
                    **stats(d.iloc[idx], old - new),
                )
            )

    fit = joint["coupled"]
    actualp = fit * mass[:, None]
    for name, ref in joint.items():
        if name == "coupled":
            continue
        comparison = ref * mass[:, None]
        compare("named", name, "all", m, comparison, actualp)
        compare("conditional", name, "all", m & y, ref, fit)
        if split == "strict" and name in ("independent", "wrong"):
            for tag, q in [
                ("multiple", z["ok"].sum(1) > 1),
                ("alive", ~z["died"]),
                ("fatal", z["died"]),
                ("blocked", z["blocked"]),
            ]:
                compare("named", name, tag, m & q, comparison, actualp)
    compare("named", "direct", "all", m, fit * direct[:, None], actualp)
    compare("named", "timed", "all", m, fit * phase[:, None], actualp)
    # Which side wins when the eventual participant is known? Diagnostic.
    sel = np.flatnonzero(m & y)
    role = z["trade"][sel]

    def conditional(p):
        r = z["outcome"][sel]
        return p[sel, r] / (p[sel, r] + p[sel, r + 10]).clip(min=1e-12)

    score = conditional(fit)
    for name, base in joint.items():
        if name == "coupled":
            continue
        old = conditional(base)
        a = (role - old) ** 2
        b = (role - score) ** 2
        rows.append(
            dict(
                task="direction",
                scope="actual_helper",
                split=split,
                model="coupled",
                ref=name,
                n=len(sel),
                events=role.sum(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                accuracy=((score >= 0.5) == role).mean(),
                ref_accuracy=((old >= 0.5) == role).mean(),
                **stats(d.iloc[sel], a - b),
            )
        )
    t = pd.DataFrame(rows)
    print(
        t[(t.split == split) & (t.scope == "all") & t.task.isin(["conditional", "named"])][
            [
                "task",
                "split",
                "ref",
                "n",
                "events",
                "base",
                "score",
                "gain",
                "series_low",
                "series_high",
                "ref_accuracy",
                "accuracy",
            ]
        ]
        .round(7)
        .to_string(index=False),
        flush=True,
    )


def main():
    z = read()
    outcomes(z)
    labels(z)
    probe(z)
    x, mat = design(z)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        m, joint, mass, direct, phase, completion = fit(z, x, mat, split)
        evaluate(rows, z, split, m, joint, mass, direct, phase)
        calls(rows, z, split, m, joint, mass, direct, phase)
        outside(z, x, split, m, joint, mass, completion, rows)
    pd.DataFrame(rows).to_csv(OUT / "viburnumcue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
