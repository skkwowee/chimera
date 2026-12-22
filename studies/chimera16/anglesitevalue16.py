"""Anglesite. Which teammate is lost, and what is left of a side?

Development spectator study on Orpiment's 7,201 eligible preplant
clocks, one quarter second after a nonlethal gun wound. Hold the
Hemimorphite probabilities of all 16 casualty scenarios fixed. Within
a scenario that has at least one further loss on a side, estimate
which of its other living players dies first by tick +128 from the
wound. Four potential slots plus no other casualty per side and four
duel states give 100 outcomes, including impossible slots at zero mass.
Break simultaneous deaths by smaller slot. Short rounds end the risk.
More than one casualty outside the duel on a side counts as just the
first. The assignments on opposite sides are conditionally independent.

Primary is round Brier, covering all strict clocks. Compare the
estimated assignments against uniform choice of one eligible player
at the SAME conditional prices. The original Hemimorphite approximation
instead removes fractional resources uniformly. Fit new prices on the
actual first additional loss identity in training only. For held
readings integrate prices over all 100 outcomes. Uniform and model
forecasts have identical expected player counts. Diagnostic oracle
assignment supplies the true identities on sides with a further
loss and keeps uniform weights on the other side. It is not a forecast.

Fit one conditional softmax pooled across sides, with the duel outcomes
enumerated in each held forecast. Geometry uses health, equipment,
role and team geometry. Rays adds sight lines. Full adds firing,
aim and motion. Earlier uses gaze from impact at current positions,
still drops velocity and angle change, wrong rotates only nonduelist
aim and action among living teammates at the read. Swapped instead
rotates predicted casualty odds among these players after fitting.
No_receiver omits candidate step and gun report proxies and turns
toward their sources. No_reports also omits recent gunfire. Earlier
keeps report turns and recent firing. Wrong keeps current geometry
and the impact angles as references. Smoke and flash proxies and
angles to hidden rivals are spectator information only. They cannot establish perception, intent or cause.

Exploratory transfer reuses Orpiment's held blend. Apply the change
in conditional Hemimorphite plant log odds to the blend separately in
each expanded scenario. Refit win given a plant by 20 s or no plant
on training rows. Mix those chances with the new plant probabilities
and average equally with the unstaged win forecast, as in Orpiment.
Frozen_mix leaves conditional plant forecasts untouched. Direct
fits from the current resources and access, with no future scenarios.
Named and defender Brier sum five squared errors per side including
the none class. Named averages the sides. Defender requires at least
two live nonduelist CTs. Carrier asks if a living nonduelist holder
at impact is the first other T casualty, requiring at least one
other possible T casualty. T_only and CT_only leave identities on
the other side uniform. Exploratory CT_only contrasts for conversion
were added after seeing the two-sided results.

The ranking diagnostic is error on sides actually suffering a loss
outside the duel with >1 candidate, splitting ties uniformly. It
uses held marginal probabilities without supplying duel outcomes.
Confidence intervals resample series and count each such side once.
Rank_error_64 conditions on actual first other loss at least one
second after the reading. This is a hindsight diagnostic only.
Only the alert analysis is eligible for prospective replay commentary.
There we consider sides with at least two candidates and forecast the
first other death on the named player's own side within 1.75 s.
Carrier refers to impact inventory, never confirmed possession at death.

Strict refits omit both teams, event and map. Also omit teams and
event without map, or just map. Series intervals hold fits fixed.
The first panel uses only the earliest eligible wound per round.
Exploratory alerts select the highest risk named other player at
the first threshold crossing per round. All probabilities, lead
times and examples describe these development demos only.
"""

import numpy as np
import pandas as pd
from hemimorphitevalue16 import force, pressure
from history16 import development
from orpimentbank16 import OUT, read
from rhodonitecue16 import degrees, groups, logistic, rotate
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from tidetail16 import intervals

SLOT = np.arange(10)
STATES = np.arange(100)
WOUND, ATTACK = (STATES % 25) // 5, STATES % 5
DUEL = STATES // 25
SCENARIO = DUEL + 4 * ((WOUND > 0) + 2 * (ATTACK > 0))
ALLOWED = 112


def setup():
    z = read()
    d = development()[0]
    r = z["r"]
    n = len(r)
    row = np.arange(n)
    z["frame"] = d.iloc[r].reset_index(drop=True)
    z["frame"]["seconds"] = z["time"]
    z["own"] = z["j"][:, None] // 5 == SLOT // 5
    z["role"] = np.stack([z["j"], z["i"]], 1)
    z["both"] = np.stack([z["own"], ~z["own"]], 1)
    z["other"] = z["both"] & (z["role"][:, :, None] != SLOT)
    candidates = np.where(z["other"])[2].reshape(n, 2, 4)
    live = z["live"][row[:, None, None], candidates]
    # Reconstruct outcomes from the event stream alone.
    events = np.load(OUT / "popfire-local.npz")["events"]
    dead = events[(events[:, 5] == 1) & (events[:, 3] >= 0)]
    keys = dead[:, 0] * 10 + dead[:, 3]
    order = np.argsort(keys)
    assert np.all(np.diff(keys[order]) > 0)
    want = r[:, None] * 10 + SLOT
    idx = order[np.searchsorted(keys[order], want).clip(max=len(keys) - 1)]
    lag = np.where(keys[idx] == want, dead[idx, 1] - z["tick"][:, None], 999999)
    assert (lag[z["live"]] > 0).all()
    pair = lag[row[:, None], z["role"]]
    age = np.where(live, lag[row[:, None, None], candidates], 999999)
    lost = age.min(2) <= ALLOWED
    who = np.where(lost, 1 + age.argmin(2), 0)
    truth = (pair <= ALLOWED) @ np.array([1, 2])
    code = 25 * truth + 5 * who[:, 0] + who[:, 1]
    np.testing.assert_array_equal(SCENARIO[code], z["truth"])
    free = (z["other"] & z["live"][:, None]).any(1)
    peer = np.where(free, rotate(free), SLOT)
    wrong = peer[row[:, None, None], candidates] == candidates
    assert not (wrong & live & (live.sum(2, keepdims=True) > 1)).any()
    lookup = np.argmax(peer[row[:, None, None], candidates][..., None] == candidates[:, :, None, :], 3)
    active = live.sum(2) > 1
    print(
        "eligible sides",
        active.sum(),
        "identity labels",
        (active & lost).sum(),
        "outside",
        lost.sum(0),
        "simultaneous",
        ((age == age.min(2, keepdims=True)).sum(2)[lost] > 1).sum(),
        "repeated",
        ((age <= ALLOWED).sum(2) > 1).sum(),
        flush=True,
    )
    z.update(
        candidates=candidates,
        available=live,
        who=who,
        age=age,
        free=free,
        peer=peer,
        lookup=lookup,
        first=code,
        actual=truth,
        active=active,
        lag=lag,
    )
    assert n == 7201
    assert (live.sum(2)[lost] > 0).all()
    return d, z


def inputs(z):
    x = z["cur"]
    k = z["kit"]
    live = z["live"]
    n = len(live)
    row = np.arange(n)[:, None]
    candidates = z["candidates"]

    def select(v):
        return v[row[:, None], candidates]

    open_ = z["seen"]
    length = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=-1)
    valid = live[:, :, None] & live[:, None, :]
    cross = valid & ((SLOT[:, None] // 5) != (SLOT // 5))
    ally = valid & ~cross & ~np.eye(10, dtype=bool)
    towardPair = (z["i"][:, None] == SLOT) | (z["j"][:, None] == SLOT)
    close = np.exp(-length / 620)
    enemy = close * cross
    friend = close * ally
    hp = x[:, :, 5]
    gear = x[:, :, 7]
    hold = k[:, :, 0] > 0
    within = np.exp(-z["dist"][:, 1].min(1) / 620)
    paired = towardPair[:, None, :]
    static = [
        hp,
        hp < 31,
        x[:, :, 6],
        gear,
        k[:, :, 10],
        hold,
        within,
        friend.max(2),
        enemy.max(2),
        enemy.sum(2),
        (enemy * paired).max(2),
        (friend * paired).max(2),
    ]
    rays = [open_.any(1), open_.sum(1), open_.any(2), (open_ * paired).any(2), (open_ * close).max(1)]
    static = select(np.stack(static, 2))
    rays = select(np.stack(rays, 2))
    old = z["old"]
    speed = np.linalg.norm(x[:, :, :2] - old[:, :, :2], axis=2)
    prev = degrees(old)
    rec = np.exp(-z["since"] / 8)
    out = {}
    for key in ["full", "earlier", "wrong", "still", "geometry", "rays", "no_reports", "no_receiver", "unconditioned"]:
        if key == "geometry":
            out[key] = static
            continue
        if key == "rays":
            out[key] = np.concatenate([static, rays], 3)
            continue
        ids = z["peer"] if key == "wrong" else np.broadcast_to(SLOT, live.shape)
        cur = x.copy()
        cur[:, :, 3:5] = (old if key == "earlier" else x)[row, ids, 3:5]
        angle = degrees(cur)
        armed = (x[row, ids, 8] > 0) & (x[row, ids, 9] == 0) & (x[row, ids, 14] <= 0)
        recent = rec[row, ids] if key != "no_reports" else 0 * rec
        alignment = np.exp(-angle / 10) * cross
        score = alignment * (0.55 + 0.45 * armed[:, :, None]) * (1 + recent[:, :, None])
        aim = score * open_
        threat = aim.max(1)
        locked = aim.max(2)
        watch = aim * towardPair[:, None, :]
        danger = (aim * towardPair[:, :, None]).max(1)
        attention = score.max(1)
        answer = (aim * (1 - alignment.transpose(0, 2, 1))).max(1)
        report = z["reports"][row, ids, ..., 1].sum(-1)
        reaction = z["reports"][row, ids, ..., 4].max(-1)
        if key in ("no_reports", "no_receiver"):
            report = 0 * report
            reaction = 0 * reaction
        actions = [
            armed,
            x[row, ids, 14] > 0,
            recent,
            threat,
            locked,
            attention,
            score.max(2),
            answer,
            danger,
            watch.max(2),
            locked * threat,
            attention * (hp < 31),
            report[:, :, 0],
            report[:, :, 1],
            reaction[:, :, 0],
            reaction[:, :, 1],
        ]
        if key not in ("still", "earlier"):
            moved = speed[row, ids]
            diff = (np.exp(-angle / 12) - np.exp(-prev / 12)) * open_
            actions.extend([moved, moved * threat, diff.max(2), diff.max(1)])
        arr = np.concatenate([static, rays, select(np.stack(actions, -1))], 3)
        out[key] = arr
    return out


def fit(z, base, cv, key):
    use = z["available"]
    choice = z["who"]
    labels = choice[:, :, None] == np.arange(1, 5)
    eligible = z["active"] & (choice > 0)
    pred = np.zeros((*choice.shape, 4, 4))
    all_states = np.arange(4)

    def features(i, j, d):
        x = base[i, j]
        if key in ("geometry", "rays", "unconditioned"):
            return x
        enemy = (d[:, None, None] & (1 << (1 - j[:, None, None]))) > 0
        friend = (d[:, None, None] & (1 << j[:, None, None])) > 0
        # Only interact the endpoint influence channels.
        y = x[:, :, [20, 22, 25, 26]]
        return np.concatenate([x, y * friend, y * enemy], 2)

    i, j = np.where(eligible)
    raw = features(i, j, z["actual"][i])
    avail = use[i, j]
    obs = labels[i, j]
    for train, test in zip(*cv, strict=True):
        ix = train[i]
        vals = raw[ix]
        mask = avail[ix]
        y = obs[ix]
        mean = vals[mask].mean(0)
        scale = vals[mask].std(0).clip(0.06)
        values = ((vals - mean) / scale).clip(-5, 5)

        def objective(beta, values=values, mask=mask, y=y):
            logits = np.where(mask, values @ beta, -1e4)
            p = softmax(logits, axis=1)
            g = ((p - y).reshape(-1) @ values.reshape(-1, len(beta))) + 16 * beta
            return -np.log((p * y).sum(1)).sum() + 8 * (beta @ beta), g

        result = minimize(
            objective, np.zeros(len(mean)), method="L-BFGS-B", jac=True, options={"ftol": 1.0e-8, "maxiter": 75}
        )
        assert result.success
        r, s = np.where(test[:, None] & use.any(2))
        a = all_states
        r, s, t = [q.ravel() for q in np.broadcast_arrays(r[:, None], s[:, None], a)]
        held = ((features(r, s, t) - mean) / scale).clip(-5, 5)
        pred[r, s, t] = softmax(np.where(use[r, s], held @ result.x, -1e4), axis=1)
    np.testing.assert_allclose(pred.sum(3), np.broadcast_to(use.any(2)[:, :, None], pred.shape[:3]))
    assert not (pred * (~use[:, :, None])).any()
    return pred


def expansion(z):
    rem = z["remain"][:, DUEL].copy()
    for s, index in enumerate([WOUND, ATTACK]):
        slot = np.eye(10)[z["candidates"][:, s]]
        rem -= np.pad(slot, ((0, 0), (1, 0), (0, 0)))[:, index]
    rem = rem.clip(0, 1)
    mat, support = force(z, rem)
    path = pressure(z, rem, support, z["dist"], "forward")
    return z["basic"][:, SCENARIO], np.concatenate([mat, path], 2), rem


def prices(z, cv, truth, basic, extra):
    n = len(truth)
    budget = z["budget"]
    ct = z["j"] >= 5
    targets = np.c_[z["case"] == 0, z["win"]] ^ ct[:, None]
    idx = np.arange(n)
    state = basic[idx, truth]
    obs = extra[idx, truth]
    out = np.zeros((*basic.shape[:2], 4))
    direct = np.zeros((n, 2))
    sign = np.where(ct, -1, 1)
    # Column zero of basic is twice the wounded-side manpower differential.
    gap = basic[:, :, 0] * sign[:, None] / 2
    planted = z["case"] == 0
    terms = np.c_[2 * sign * planted, 2 * planted, sign * planted * gap[idx, truth]]
    for a, b in zip(*cv, strict=True):
        u = budget[a]
        h = np.c_[np.ones(n), ((budget - u.mean(0)) / u.std(0).clip(0.025)).clip(-5, 5)]
        q = obs[a]
        mu = q.mean(0)
        scale = q.std(0).clip(0.025)
        tr = np.c_[h[a], state[a], 0.50 * ((q - mu) / scale).clip(-5, 5)]
        test = np.concatenate([basic[b], 0.50 * ((extra[b] - mu) / scale).clip(-5, 5)], 2)
        for j, y in enumerate(targets.T):
            coef = logistic(tr, y[a], penalty=100)
            p = expit((h[b] @ coef[: h.shape[1]])[:, None] + test @ coef[h.shape[1] :])
            out[b, :, j] = np.where(ct[b, None], 1 - p, p)
            if basic.shape[1] == 16:
                # Use pre-casualty resources on BOTH train and test in the direct control.
                r = extra[a, 0]
                m = r.mean(0)
                dev = r.std(0).clip(0.025)
                direct_train = np.c_[h[a], 0.50 * ((r - m) / dev).clip(-5, 5)]
                direct_test = np.c_[h[b], 0.50 * ((extra[b, 0] - m) / dev).clip(-5, 5)]
                prob = expit(direct_test @ logistic(direct_train, y[a], penalty=100))
                direct[b, j] = np.where(ct[b], 1 - prob, prob)
        coef = logistic(np.c_[tr, terms[a]], targets[a, 1], penalty=100)
        raw = (h[b] @ coef[: h.shape[1]])[:, None] + test @ coef[h.shape[1] : -3]
        yes = raw + 2 * sign[b, None] * coef[-3] + 2 * coef[-2] + sign[b, None] * gap[b] * coef[-1]
        for j, val in enumerate((yes, raw), 2):
            out[b, :, j] = expit(np.where(ct[b, None], -val, val))
    return out, direct


def transfer(z, s, old, price, original):
    # Reproduce Orpiment's blend exactly before applying identity updates.
    def take(file, keys):
        with np.load(OUT / file) as f:
            for k in ("r", "tick"):
                np.testing.assert_array_equal(f[k], z[k])
            return tuple(f[k].astype(float) for k in keys)

    reach, direct = take("orpimentreach-plant-local.npz", [s + "_full_plant", s + "_direct_plant"])
    (cargo,) = take("orpimentcargo-input-local.npz", [s])
    mix = (reach + direct + cargo) / 3
    base = original[:, :2].copy()
    base[:, 0] = (mix * z[s]).sum(1)
    base[:, 1] = 0.5 * (original[:, 1] + ((old[:, :, 2] * mix + old[:, :, 3] * (1 - mix)) * z[s]).sum(1))
    if s == "strict":
        ref_plant, ref_win = take("orpimentscore-review-local.npz", ["plant", "win"])
        np.testing.assert_allclose(base, np.c_[ref_plant, ref_win], atol=1e-7)
    frozen = mix[:, SCENARIO]
    revised = expit(logit(frozen.clip(1e-8, 1 - 1e-8)) + logit(price[:, :, 0]) - logit(old[:, SCENARIO, 0]))

    def staged(q):
        return 0.5 * (price[:, :, 1] + price[:, :, 2] * q + price[:, :, 3] * (1 - q))

    return base, np.stack([revised, staged(revised), staged(frozen)], 2)


def expand(z, s, p):
    q = np.pad(p, ((0, 0), (0, 0), (0, 0), (1, 0)), constant_values=1)
    w = z[s][:, SCENARIO] * q[:, 0, DUEL, WOUND] * q[:, 1, DUEL, ATTACK]
    np.testing.assert_allclose(w @ np.eye(16)[SCENARIO], z[s], atol=1e-10)
    assert not (w < 0).any()
    return w


def by_side(w):
    p = w.reshape(-1, 4, 5, 5)
    return np.stack([p.sum((1, 3)), p.sum((1, 2))], 1)


def diagnose(z, s, rows, loss, scope, model="full"):
    for name, u in scope.items():
        for task, values in loss.items():
            ref = values[model]
            valid = u[np.isfinite(ref[u])]
            keys = [k for k in values if k != model]
            if task in ("carrier", "defender"):
                keys = [k for k in keys if k not in ("T_only", "CT_only")]
            cost = np.stack([values[k][valid] for k in keys], 1)
            diff = cost - ref[valid, None]
            weight = np.ones(len(valid))
            if task in z["ranking"]:
                weight = z["ranking"][task][valid].sum(1)
            stats = intervals(z["frame"].iloc[valid], weight, diff)
            for m, k in enumerate(keys):
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        task=task,
                        model=model,
                        ref=k,
                        n=int(weight.sum()),
                        score=np.average(ref[valid], weights=weight),
                        base=np.average(cost[:, m], weights=weight),
                        gain=np.average(diff[:, m], weights=weight),
                        **{j: v[m] for j, v in stats.items()},
                    )
                )
                if (
                    model == "full"
                    and name == "all"
                    and k in ("fractional", "uniform", "orpiment", "direct")
                    and task in ("win", "named", "carrier", "plant", "mix_win", "mix_plant")
                ):
                    print(
                        s,
                        task,
                        k,
                        *(
                            f"{v:.8f}"
                            for v in [
                                ref[valid].mean(),
                                cost[:, m].mean(),
                                diff[:, m].mean(),
                                stats["series_low"][m],
                                stats["series_high"][m],
                            ]
                        ),
                        flush=True,
                    )


def earliest(z, eligible):
    idx = np.flatnonzero(eligible)
    idx = idx[np.argsort(z["tick"][idx], kind="stable")]
    return idx[np.unique(z["r"][idx], return_index=True)[1]]


def alerts(z, s, rows, prob, prices):
    n = len(z["r"])
    idx = np.arange(n)
    risk = np.where(z["active"][:, :, None], prob["full"][:, :, 1:], 0).reshape(n, -1)
    side, who = divmod(risk.argmax(1), 4)
    target = z["candidates"][idx, side, who]
    hit = z["who"][idx, side] == who + 1
    lead = z["age"][idx, side, who] / 64
    high = risk.max(1)
    for threshold in [0.15, 0.25, 0.35, 0.5]:
        ix = earliest(z, high >= threshold)
        if not len(ix):
            continue
        first = earliest(z, z["active"].any(1))
        p = high[ix]
        y = hit[ix]
        rows.append(
            dict(
                split=s,
                task="alert",
                scope="first_crossing",
                model="full",
                cut=threshold,
                n=len(ix),
                eligible=len(first),
                coverage=len(ix) / len(first),
                forecast=p.mean(),
                observed=y.mean(),
                misses=(~y).sum(),
                hits=y.sum(),
                lead_hit=np.median(lead[ix][y]) if y.any() else np.nan,
                score=np.mean((p - y) ** 2),
                base=np.mean((prob["uniform"][ix, side[ix], 1 + who[ix]] - y) ** 2),
            )
        )
        if threshold != 0.25:
            continue
        print("alerts", rows[-1], flush=True)
        if s != "strict":
            continue
        for good in [True, False]:
            sub = ix[y == good]
            if not len(sub):
                continue
            # Illustrative high-confidence hit and false alarm, preferably carrier.
            marked = z["kit"][sub, target[sub], 0] > 0
            if marked.any():
                sub = sub[marked]
            i = sub[high[sub].argmax()]
            j = target[i]
            row = z["frame"].iloc[i]
            rivals = (j // 5 != SLOT // 5) & z["live"][i]
            open_ = z["seen"][i, :, j] & rivals
            example = dict(
                split=s,
                scope="first_crossing",
                task="example",
                model="full",
                cut=threshold,
                pair=row["pair"],
                demo=row["demo"],
                map=row["map"],
                round=row["round"],
                tick=z["tick"][i],
                seconds=z["time"][i],
                victim=z["j"][i],
                shooter=z["i"][i],
                slot=j,
                carrier=z["kit"][i, j, 0] > 0,
                hp=z["cur"][i, j, 5],
                clear_rivals=open_.sum(),
                closest_aim=z["aim"][i, open_, j].min() if open_.any() else np.nan,
                forecast=high[i],
                observed=int(good),
                other_death=z["who"][i, side[i]] > 0,
                target_died=lead[i] <= ALLOWED / 64,
                lead_hit=lead[i] if good else np.nan,
                t_win=prices["full"][i, 1],
                t_base=prices["fractional"][i, 1],
                t_won=z["win"][i],
            )
            rows.append(example)
            print("example", example, flush=True)


def main():
    d, z = setup()
    x = inputs(z)
    eligible = (z["who"] > 0) & z["active"]
    z["ranking"] = {"rank_error": eligible, "rank_error_64": eligible & (z["age"].min(2) >= 64)}
    n = len(z["r"])
    idx = np.arange(n)
    basic, extra, rem = expansion(z)
    truth = np.eye(100)[z["first"]]
    labels = by_side(truth)
    np.testing.assert_array_equal(labels.argmax(2), z["who"])
    ct = z["j"] >= 5
    t = ct.astype(int)
    carrier = z["kit"][idx[:, None], z["candidates"][idx, t], 0] > 0
    carrier &= z["available"][idx, t]
    assert (carrier.sum(1) <= 1).all()
    carrier_mask = carrier.any(1) & z["active"][idx, t]
    c = carrier.argmax(1) + 1
    a = z["available"]
    uniform = np.broadcast_to((a / a.sum(2, keepdims=True).clip(1))[:, :, None, :], (n, 2, 4, 4))
    oracle = np.where((z["who"] > 0)[:, :, None, None], labels[:, :, None, 1:], uniform)
    scope = {"all": idx, "first": earliest(z, np.ones(n, bool))}
    rows = []
    for s, cv in groups(d, z):
        print("split", s, flush=True)
        old, direct = prices(z, cv, z["truth"], z["basic"], z["access"])
        original = (old * z[s][:, :, None]).sum(1)
        if s == "strict":
            np.testing.assert_allclose(original[:, :2], z["baseline"], atol=1e-8)
        price, _ = prices(z, cv, z["first"], basic, extra)
        previous, staged = transfer(z, s, old, price, original)
        p = dict(uniform=uniform, hindsight=oracle)
        for key, base in x.items():
            if s != "strict" and key not in ("full", "rays"):
                continue
            p[key] = fit(z, base, cv, key)
        p["swapped"] = np.take_along_axis(p["full"], z["lookup"][:, :, None, :], axis=3)
        for label, side in (("T_only", t), ("CT_only", 1 - t)):
            p[label] = uniform.copy()
            p[label][idx, side] = p["full"][idx, side]
        results = {"fractional": original, "direct": direct}
        mixed = {"orpiment": previous}
        loss = {
            k: {}
            for k in ["named", "joint", "carrier", "defender", "win", "plant", "mix_win", "mix_plant", *z["ranking"]]
        }
        prob = {}
        for k, v in p.items():
            w = expand(z, s, v)
            if k == "uniform":
                np.testing.assert_allclose(
                    (rem * w[:, :, None]).sum(1), (z["remain"] * z[s][:, :, None]).sum(1), atol=1e-10
                )
            q = by_side(w)
            prob[k] = q
            side_cost = ((q - labels) ** 2).sum(2)
            loss["named"][k] = side_cost.mean(1)
            # If a law is identically zero, break ties among living candidates only.
            other = q[:, :, 1:]
            selected = (other == other.max(2, keepdims=True)) & z["available"]
            correct = (selected * labels[:, :, 1:]).sum(2) / selected.sum(2).clip(1)
            for metric, voters in z["ranking"].items():
                total = voters.sum(1)
                loss[metric][k] = np.where(total > 0, 1 - (voters * correct).sum(1) / total.clip(1), np.nan)
            loss["joint"][k] = ((w - truth) ** 2).sum(1)
            loss["carrier"][k] = np.where(carrier_mask, (q[idx, t, c] - labels[idx, t, c]) ** 2, np.nan)
            loss["defender"][k] = np.where(z["active"][idx, 1 - t], side_cost[idx, 1 - t], np.nan)
            results[k] = (w[:, :, None] * price[:, :, :2]).sum(1)
            mixed[k] = (w[:, :, None] * staged).sum(1)
        for k, v in mixed.items():
            loss["mix_plant"][k] = (v[:, 0] - (z["case"] == 0)) ** 2
            loss["mix_win"][k] = (v[:, 1] - z["win"]) ** 2
        loss["mix_win"]["frozen_mix"] = (mixed["full"][:, 2] - z["win"]) ** 2
        for k, v in results.items():
            loss["plant"][k] = (v[:, 0] - (z["case"] == 0)) ** 2
            loss["win"][k] = (v[:, 1] - z["win"]) ** 2
        diagnose(z, s, rows, loss, scope)
        exploratory = {
            label: {k: loss[label][k] for k in ("CT_only", "uniform", "orpiment")} for label in ("mix_win", "mix_plant")
        }
        diagnose(z, s, rows, exploratory, scope, "CT_only")
        alerts(z, s, rows, prob, results)
    pd.DataFrame(rows).to_csv(OUT / "anglesitevalue.csv", index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
