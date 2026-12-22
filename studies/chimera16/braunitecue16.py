"""Braunite. Who reaches the killer and who gets drawn into a different fight?

Pyrolusite development sample, 0 to 7 ticks after a gun kill. For
each living rival, identify their first opposing gun damage exchange
after the reading through kill +96 ticks. Did they exchange with the
killer, with another enemy, or neither? A simultaneous first exchange
with both is residual. An exchange counts damage in either direction.
Primary summed three-way Brier over living rivals, first averaging
within the same clock and killer. Compare Full with Current on strict
folds. Rounds can repeat. First keeps the earliest eligible reading
and lowest shooter slot per round. All secondary analyses exploratory.

Current adds the killer's other living teammates and their direct
pressure to Pyrolusite Motion. Full adds opening estimates for those
teammates at +125 and +375 ms, recent cues, and whether other rivals
can also target them. Preserve gaze, stance and smoke. Ray inputs are
static wall and smoke approximations, with shoulders plus head and
chest. Motion is capped before walls but ignores acceleration, floor
and hull. Reverse and Stale change the last 125 ms stride to its
negative or the previous stride. Wrong substitutes a living teammate's
stride when possible. Each control leaves the initial duel unchanged.
Rival_only freezes the other shooter. Helper_only freezes the rival.
A step or gun event 16 through 31 ticks earlier within 1100 or 2000
units counts as a possible cue if no listener teammate also emits
in range. Missing reports are absent. These are spectator predictions.
No inference of perception, communication, tactical intent or causation.

Model any exchange then the conditional probability of meeting the
killer first. Given this route, model the first hit direction within
the duel. Compare staged trade risk against a direct model. The four
training labels are rival hits killer first, receives first, exchanges
elsewhere first, or none. Tied direction within the same pair favors
the rival hitting. A trade is a rival gun kill of the initial killer
after the reading and by the same deadline, even with intervening
kills. A countertrade requires a different enemy to gun kill this rival
strictly later within 96 ticks of their trade. Survival requires no
death by that second deadline. Any other loss shares the residual
for the joint name score. All clocks end at round end if earlier.
Fit on training labels and marginalize all paths in held series.
Compare current with projected conditional countertrade forecasts
among observed trades as a separate hindsight diagnostic. Price the
whole joint forecast using compact shared resources and both surviving
trade and countertrade outcomes. No held outcomes enter predictions.

Regularized logistic models, one joint Newton update for feature
extensions. Strict excludes both teams, event and map. Teams allows
map. Maps excludes map. Fixed forecast intervals resample series.
"""

import numpy as np
import pandas as pd
from pyrolusitecue16 import (
    OUT,
    assess,
    cohort,
    degrees,
    expit,
    forecast,
    groups,
    inputs,
    logistic,
    norm,
    rays,
    summary,
    window,
)


def labels(z, y, a, r):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    pos, ev = window(e, z["r"][a], z["tick"][a], 192)
    _, t, src, dst, gun, kind, damage = ev.T
    actor = r[pos]
    killer = z["killer"][a[pos]]
    tick = t - z["tick"][a[pos]]
    early = tick <= 96 - z["age"][a[pos]]
    other = np.where(src == actor, dst, src)
    involve = ((src == actor) | (dst == actor)) & (other >= 0) & (other // 5 != actor // 5)
    hp = involve & (kind == 0) & (gun == 1) & (damage > 0) & early
    dead = (kind == 1) & (dst == actor)
    gunloss = dead & involve & (gun == 1)

    def first(mask):
        out = np.full(len(a), 999)
        np.minimum.at(out, pos[mask], tick[mask])
        return out

    challenge = first(hp & (other == killer))
    diverted = first(hp & (other != killer))
    casualty = first(dead)
    intercepted = first(gunloss & (src != killer) & early)
    attack = first(hp & (src == actor) & (other == killer))
    traded = first(involve & (kind == 1) & (gun == 1) & (src == actor) & (dst == killer) & early)
    opponent = traded < 999
    back = gunloss & (src != killer) & (tick > traded[pos]) & (tick <= traded[pos] + 96)
    counter = first(back)
    survive = opponent & (casualty > traded + 96)
    state = np.zeros(len(a), int)
    state[challenge < diverted] = 1
    state[diverted < challenge] = 2
    ties = (challenge == diverted) & (challenge < 999)
    assert (casualty[opponent] >= traded[opponent]).all()
    np.testing.assert_array_equal(np.bincount(a, opponent, minlength=len(z["r"])), y["trade"])
    print(
        "roles",
        len(a),
        np.bincount(state),
        ties.sum(),
        (attack < 999).sum(),
        (challenge < 999).sum(),
        (intercepted < challenge).sum(),
    )
    print(
        "trade",
        opponent.sum(),
        np.bincount(state[opponent]),
        "counter",
        (counter < 999).sum(),
        "survived",
        survive.sum(),
        "other",
        (opponent & ~survive & (counter == 999)).sum(),
    )
    route = np.where(state == 1, 1 + (attack > challenge), np.where(state == 2, 3, 0)).astype(int)
    assert not (survive & (counter < 999)).any()
    gunman = np.full(len(a), -1)
    gunman[pos[back]] = src[back]
    cut = np.full(len(a), -1)
    moved = hp & (other != killer) & (tick == diverted[pos])
    cut[pos[moved]] = other[moved]
    return dict(
        state=state,
        route=route,
        challenge=challenge,
        diverted=diverted,
        intercepted=intercepted,
        opponent=opponent,
        traded=traded,
        back=counter < 999,
        counter=counter,
        survive=survive,
        gunman=gunman,
        cut=cut,
    )


def outside(z, a, r):
    now, mid, old = z["x"].transpose(1, 0, 2, 3)
    n = len(a)
    slots = np.arange(10)
    k = z["killer"][a]
    live = now[:, :, 5] > 0
    eligible = (slots != k[:, None]) & (slots // 5 == k[:, None] // 5) & live[a]
    ix, h = np.where(eligible)
    # H is a second player able to fight the rival R, outside the
    # initial engagement with K. Use Pyrolusite motion for H against R.
    u = a[ix]
    p = r[ix]
    cur, moves = rays(z, u, h, p)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    shot = np.exp(-z["activity"][:, :, 0] / 12)
    angle = np.exp(-degrees(now) / 12)
    before = np.exp(-degrees(old) / 12)
    distance = norm(now[u, h, :3] - now[u, p, :3])
    close = np.exp(-distance / 600)
    facing = angle[u, h, p]
    answer = angle[u, p, h]
    intent = angle[u, p, k[ix]]
    burst = shot[u, h]
    attack = np.exp(-z["last_hit"][u, h, p] / 15)
    receive = np.exp(-z["last_hit"][u, p, h] / 15)
    threat = cur[:, 0, 2] * ready[u, h]
    pull = cur[:, 1, 2] * ready[u, p]
    past = z["seen"][u, 1, h, p]
    angle_gap = now[u, h, :3] - now[u, p, :3]
    to_k = now[u, k[ix], :3] - now[u, p, :3]
    cosine = (to_k * angle_gap).sum(1) / (norm(to_k) * distance).clip(1)
    flank = (1 - cosine.clip(-1, 1)) * 0.5

    def pool(*x):
        out = np.zeros((n, len(x)))
        np.maximum.at(out, ix, np.column_stack(x))
        return out

    direct = pool(
        close,
        past,
        cur[:, 0, 0],
        cur[:, 1, 0],
        facing,
        answer,
        burst,
        attack,
        receive,
        threat,
        pull,
        threat * burst,
        pull * (1 - intent),
        threat * flank,
        threat * intent,
        answer * (1 - intent),
        (facing - before[u, h, p]).clip(0),
        (answer - before[u, p, h]).clip(0),
    )
    # For every H, test if another rival can challenge H while H
    # pressures R. Exclude R's own line in this assessment.
    other = np.zeros((len(live), 10, 10))
    other[u, h, p] = np.maximum(cur[:, 1, 2], moves["fresh"][:, 1, :, 2].max(1)) * ready[u, p]
    cover = (other[u, h] * (slots != p[:, None])).max(1)

    def build(tag):
        v = moves[tag]
        see = v[:, :, :, 0].max((1, 2))
        aligned = v[:, :, :, 2].max(2)
        aim = aligned[:, 0] * ready[u, h]
        fight = aligned[:, 1] * ready[u, p]
        return pool(
            see,
            aim,
            fight,
            fight * (1 - intent),
            aim * intent,
            aim * burst,
            see * attack,
            aim * flank,
            aim * (~cur[:, 0, 0].astype(bool)),
            fight * (~cur[:, 1, 0].astype(bool)),
        )

    projection = build("fresh")
    peak = np.maximum(threat, moves["fresh"][:, 0, :, 2].max(1) * ready[u, h])
    screen = pool(cover, peak * cover, peak * (1 - cover), pull * cover, attack * cover)
    reports = []
    # Frozen previous bearing controls the timing of cue-response proxies.
    dist = norm(old[:, None, :, :3] - old[:, :, None, :3])
    team = (slots[:, None] // 5 == slots[None] // 5) & (slots[:, None] != slots[None])
    for c, radius in enumerate((1100, 2000)):
        hear = (dist < radius) & z["emit"][:, 1, c, None, :] & (old[:, None, :, 5] > 0)
        cue = hear & ~(hear & team).any(2, keepdims=True)
        reports.append(
            pool(
                cue[u, h, p] * (facing - before[u, h, p]).clip(0),
                cue[u, p, h] * (answer - before[u, p, h]).clip(0),
                cue[u, h, p] * facing,
                cue[u, p, h] * answer,
            )
        )
    sound = np.column_stack(reports)
    forms = dict(
        current=direct,
        motion=np.c_[direct, projection],
        full=np.c_[direct, projection, screen, sound],
        mute=np.c_[direct, projection, screen],
        no_cover=np.c_[direct, projection, sound],
    )
    for key, tag in (
        ("wrong", "wrong"),
        ("stale", "stale"),
        ("reverse", "reverse"),
        ("rival_only", "rival_only"),
        ("helper_only", "killer_only"),
    ):
        forms[key] = np.c_[direct, build(tag), screen, sound]
    return forms, eligible.any(1), pool(cur[:, 0, 0], cur[:, 1, 0]).max(1) > 0


def race(base, forms, has, m, cv):
    active = m["state"] > 0
    challenge = m["state"] == 1
    seen, direct = forecast(base, forms, dict(active=active, trade=m["opponent"]), cv)
    assert seen.all()
    seen, pick = forecast(base, forms, dict(pick=challenge), (cv[0] & active, cv[1]))
    assert seen.all()
    pred = {}
    for name, fire in direct["active"].items():
        p = np.where(has, pick["pick"][name], 1.0)
        pred[name] = np.c_[1 - fire, fire * p, fire * (1 - p)]
    return pred, direct["trade"]


def conditional(z, a, r, m, forms, has, cv):
    # Learn direction and pricing only from outer training examples.
    now = z["x"][:, 0]
    k = z["killer"][a]
    current = degrees(now)
    gaze = np.exp(-current / 12)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    basic = [
        np.c_[
            z["age"][a] / 8,
            z["frame"].seconds.to_numpy()[a] / 90,
            r < 5,
            np.exp(-norm(now[a, k, :3] - now[a, r, :3]) / 650),
        ]
    ]
    for i, j in ((r, k), (k, r)):
        same = (i[:, None] // 5 == np.arange(10) // 5) & (now[a, :, 5] > 0)
        basic.append(
            np.c_[
                same.sum(1),
                now[a, i, 5] / 100,
                now[a, i, 7] / 4500,
                ready[a, i],
                gaze[a, i, j],
                np.exp(-z["last_hit"][a, i, j] / 16),
                np.exp(-z["activity"][a, i, 0] / 16),
                z["seen"][a, 0, i, j],
            ]
        )
    x = np.column_stack(basic).astype(float)
    n = len(a)
    first = np.zeros(n)
    value = np.zeros((n, 4))
    back = {key: np.zeros(n) for key in ("raw", "current", "full", "wrong", "stale", "reverse", "flat")}
    other = np.zeros(n)
    challenge = m["state"] == 1
    trades = m["opponent"]
    clean = m["survive"] | m["back"]
    for tr, te in zip(*cv, strict=True):

        def standard(block, tr=tr, te=te):
            fit = block[tr]
            mu = fit.mean(0)
            scale = fit.std(0).clip(0.025)
            return ((fit - mu) / scale).clip(-5, 5), ((block[te] - mu) / scale).clip(-5, 5)

        xx, xt = standard(x)
        xx = np.c_[np.ones(len(xx)), xx]
        xt = np.c_[np.ones(len(xt)), xt]
        take = challenge[tr]
        first[te] = expit(xt @ logistic(xx[take], m["route"][tr][take] == 1, penalty=100))
        indicator = np.eye(4)[m["route"][tr]][:, 1:]
        coef = logistic(np.c_[xx, 8 * indicator], trades[tr], penalty=100)
        value[te] = expit((xt @ coef[:-3])[:, None] + np.r_[0, 8 * coef[-3:]])
        # Treat rare other deaths among actual traders as a separate
        # constant-probability residual estimated on training cases.
        other[te] = 1 - clean[tr][trades[tr]].mean()
        subset = (has & clean)[tr]
        target = m["back"][tr][subset]
        for key in back:
            if key == "flat":
                back[key][te] = has[te] * target.mean()
                continue
            bx, btest = xx[subset], xt
            if key != "raw":
                # Scale only the realized trade training subset, using identical
                # rows for the current and projected estimators.
                train = forms[key][tr][subset]
                mu = train.mean(0)
                sd = train.std(0).clip(0.025)
                bx = np.c_[bx, ((train - mu) / sd).clip(-5, 5)]
                btest = np.c_[btest, ((forms[key][te] - mu) / sd).clip(-5, 5)]
            back[key][te] = has[te] * expit(btest @ logistic(bx, target, penalty=120))
    return first, value, back, other


def paths(z, a, r, m, pred, direct, first, value, back, other):
    n = len(z["r"])
    out = {}

    # Keep scores over the original four possible teammates by roster
    # slot. The dead victim's slot gets zero and residual includes no trade.
    def assign(prob):
        mass = np.zeros((n, 5))
        mass[a, r % 5] = prob
        return np.c_[mass, 1 - mass.sum(1)]

    for name, prob in pred.items():
        w = np.c_[prob[:, 0], prob[:, 1] * first, prob[:, 1] * (1 - first), prob[:, 2]]
        out[name] = (w * value).sum(1)
    out["direct"] = direct["full"]
    out["direct_current"] = direct["current"]
    out["direct_pair"] = direct["raw"]
    out["known_route"] = (np.eye(4)[m["route"]] * value).sum(1)
    out["freeze"] = out["full"]
    out["flat"] = out["full"]
    bank = {tag: {} for tag in ("trade", "survive", "counter", "named", "joint")}
    for key, weight in out.items():
        # Marginal probabilities can disagree, constrain their sum to one.
        p = weight / np.bincount(a, weight, minlength=n).clip(1)[a]
        tag = {"direct": "full", "direct_current": "current", "direct_pair": "raw", "freeze": "current"}.get(key, key)
        rate = back.get(tag, back["full"])
        living = assign(p * (1 - other) * (1 - rate))[:, :5]
        punish = assign(p * (1 - other) * rate)[:, :5]
        bank["named"][key] = assign(p)
        bank["trade"][key] = 1 - bank["named"][key][:, -1]
        bank["survive"][key] = living.sum(1)
        bank["counter"][key] = punish.sum(1)
        bank["joint"][key] = np.c_[living, punish, 1 - (living + punish).sum(1)]
    actual = dict(named=assign(m["opponent"]), joint=assign(m["survive"]))
    safe = actual["joint"][:, :5]
    loss = assign(m["back"])[:, :5]
    actual.update(
        joint=np.c_[safe, loss, 1 - (safe + loss).sum(1)],
        trade=1 - actual["named"][:, -1],
        survive=safe.sum(1),
        counter=loss.sum(1),
    )
    return actual, bank


def prices(compact, actual, bank, y, cv):
    keys = ("raw", "current", "full", "direct", "wrong", "reverse", "stale", "freeze")
    win = {k: np.zeros(len(compact)) for k in (*keys, "resources", "oracle")}
    for tr, te in zip(*cv, strict=True):
        x = compact[tr]
        normed = ((compact - x.mean(0)) / x.std(0).clip(0.025)).clip(-5, 5)
        design = np.c_[np.ones(len(compact)), normed]
        u = design[tr]
        v = design[te]
        win["resources"][te] = expit(v @ logistic(u, y["win"][tr], penalty=100))
        coef = logistic(np.c_[u, 6 * actual["survive"][tr], 6 * actual["counter"][tr]], y["win"][tr], penalty=100)
        value = expit((v @ coef[:-2])[:, None] + np.r_[6 * coef[-2:], 0])
        for k in (*keys, "oracle"):
            s, h = (actual[t] if k == "oracle" else bank[t][k] for t in ("survive", "counter"))
            win[k][te] = (np.c_[s[te], h[te], 1 - s[te] - h[te]] * value).sum(1)
    actual["win"] = y["win"]
    bank["win"] = win


def check(p):
    for value in p.values():
        assert np.isfinite(value).all() and value.min() >= -1e-6 and value.max() <= 1.000001
        if value.ndim > 1:
            np.testing.assert_allclose(value.sum(1), 1, atol=1e-6)


def panel(rows, z, a, split, task, target, pred, mask):
    # Sum Brier across outcomes for each rival, then average among
    # eligible rivals at a reading. Retain first reading after this mask.
    check(pred)
    n = len(z["r"])
    count = np.bincount(a[mask], minlength=n)
    ix = np.flatnonzero(count)

    def means(values):
        return np.bincount(a[mask], values[mask], minlength=n)[ix] / count[ix]

    score = {name: np.sqrt(means(((p - target) ** 2).reshape(len(a), -1).sum(1))) for name, p in pred.items()}
    assess(rows, dict(r=z["r"][ix]), z["frame"].iloc[ix], split, task, np.zeros(len(ix)), score, ["full"])
    for item in rows:
        if item["split"] == split and item["task"] == task:
            item["observed"] = None
            item["forecast"] = None
    print(split, task, len(ix), {k: round(float(np.mean(v * v)), 6) for k, v in score.items()}, flush=True)


def slot(p):
    return ("T" if p < 5 else "CT") + str(p % 5 + 1) if p >= 0 else "-"


def calls(rows, z, a, r, m, pred, actual, bank):
    n = len(z["r"])
    loc = np.full((n, 5), -1)
    loc[a, r % 5] = np.arange(len(a))
    for task, threshold in (("screen", 0.4), ("survivor", 0.2)):
        if task == "screen":
            matrix = np.zeros_like(loc, float)
            matrix[a, r % 5] = pred["full"][:, 2]
            baseline = np.zeros_like(matrix)
            baseline[a, r % 5] = pred["current"][:, 2]
            result = m["state"] == 2
            lag = m["diverted"]
        else:
            matrix = bank["joint"]["full"][:, :5]
            baseline = bank["joint"]["current"][:, :5]
            result = m["survive"]
            lag = m["traded"]
        prob = matrix.max(1)
        who = matrix.argmax(1)
        selected = np.flatnonzero(prob >= threshold)
        ix = selected[np.unique(z["r"][selected], return_index=True)[1]]
        key = loc[ix, who[ix]]
        assert (key >= 0).all()
        correct = result[key]
        times = lag[key[correct]]
        print("calls", task, len(ix), correct.sum(), round(prob[ix].mean(), 4), np.median(times) / 64, flush=True)
        rows.append(
            dict(
                split="strict",
                scope="first_call",
                task=task,
                n=len(ix),
                model="full",
                hits=correct.sum(),
                rounds=len(np.unique(z["r"])),
                forecast=prob[ix].mean(),
                observed=correct.mean(),
                threshold=threshold,
                lead_s=np.median(times) / 64,
                lead32=(times >= 32).sum(),
            )
        )
        for good in (correct, ~correct, correct & (lag[key] >= 32), m["back"][key]):
            if not good.any():
                continue
            link = key[good]
            cases = ix[good]
            j = link[(prob[cases] - baseline[cases, who[cases]]).argmax()]
            i = a[j]
            row = z["frame"].iloc[i]
            print(
                "example",
                task,
                row.series,
                row.demo,
                row["round"],
                z["tick"][i],
                z["age"][i],
                slot(z["killer"][i]),
                slot(z["victim"][i]),
                slot(r[j]),
                slot(m["cut"][j]),
                slot(m["gunman"][j]),
                "C D T B",
                m["challenge"][j],
                m["diverted"][j],
                m["traded"][j],
                m["counter"][j],
                np.round([baseline[i, who[i]], prob[i]], 3),
                "K win",
                row.win == (z["killer"][i] < 5),
                flush=True,
            )


def main():
    d, z, y, _ = cohort()
    a, r, b, duel, _, _ = inputs(z)
    m = labels(z, y, a, r)
    compact, _ = summary(z, a, r, b, duel)
    forms, has, open_ = outside(z, a, r)
    base = np.c_[b, duel["motion"]]
    print("design", base.shape, forms["full"].shape, "current line", open_.sum(), flush=True)
    rows = []
    for split, cv in groups(d, z):
        fc = tuple(x[:, a] for x in cv)
        pred, direct = race(base, forms, has, m, fc)
        route = np.eye(3)[m["state"]]
        all_rows = np.ones(len(a), bool)
        panel(rows, z, a, split, "race", route, pred, all_rows)
        panel(rows, z, a, split, "hidden", route, pred, has & ~open_)
        for j, name in ((1, "challenge"), (2, "screen")):
            panel(rows, z, a, split, name, route[:, j], {k: v[:, j] for k, v in pred.items()}, all_rows)
        first, value, back, other = conditional(z, a, r, m, forms, has, fc)
        clean = m["survive"] | m["back"]
        check(back)
        assess(
            rows,
            dict(r=z["r"][a[clean]]),
            z["frame"].iloc[a[clean]],
            split,
            "conditional",
            m["back"][clean],
            {k: v[clean] for k, v in back.items()},
            ["full"],
        )
        actual, bank = paths(z, a, r, m, pred, direct, first, value, back, other)
        prices(compact, actual, bank, y, cv)
        for task, values in bank.items():
            check(values)
            assess(rows, z, z["frame"], split, task, actual[task], values, ["full"])
            print(
                split,
                task,
                {k: round(float(((v - actual[task]) ** 2).sum() / len(v)), 6) for k, v in values.items()},
                flush=True,
            )
        if split == "strict":
            calls(rows, z, a, r, m, pred, actual, bank)
    pd.DataFrame(rows).to_csv(OUT / "braunitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
