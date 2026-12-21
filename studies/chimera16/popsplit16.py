"""Split two-second flash follow-up into occurrence and conditional identity.

Development only. As in popfire16, the clock is the detonation, and the
risk set is all five players on the throwing team whenever at least one
opponent has a fresh flash report. A positive needs a unique first directed
firearm hit on any such opponent, not merely damage by the throwing team.
No-hit and tied edges are the sixth class. No post-detonation pose is used.

Three inner folds grouped by series supply calibration predictions entirely
within each outer training set. Final fits reuse the full outer training set.
Resample series with predictions fixed, keeping all calls from a round
together. The maps and teams tests use the same scored detonations.

Joint fits a shared logit against a null class. Split fits occurrence from
mean and maximum actor features then multiplies by an independent rank.
Guided adds two concentration measures (maximum and squared probability
sum) to team means plus rank-weighted player features. Misguided rotates
those weights only inside the gate. Guided_temp uses the same gate and
applies an inner-series temperature to the final conditional rank only.

On score rows gain is joint loss minus model loss. Guide_gain is model
loss minus guided loss. Other matched comparisons use the named reference
minus model loss. Gate and rank intervals are relative to joint, with
rank evaluated on positives only. On call rows rate and prob are exact
player precision and its mean forecast. Correct_gain counts additional
correct calls relative to joint per eligible round including abstentions.
Single thresholds are chronological and never use later opportunities.
The top_* scopes group by the held conditional split rank maximum before
temperature calibration. They do not condition on observed contact.
All intervals are exploratory and unadjusted for multiple comparisons.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fusehunt16 import fit as joint_fit
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from popfire16 import design as fire_design
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


def opportunity(z, field, targets, sel):
    """Joint readiness on the same target vs maxima on different targets.

    Use pre-event positions and facing, plus static and smoke rays at the
    detonation. Reported flash durations are proxies, not exact blindness.
    All shooter, target and motion scores are fixed before fitting.
    """
    n = len(sel)
    idx = np.arange(n)[:, None]
    team = z["who"][sel, None] // 5
    ally = team * 5 + np.arange(5)
    enemy = (1 - team) * 5 + np.arange(5)
    now = z["x"][sel, 3]
    previous = z["x"][sel, 2]
    before = np.where(previous[..., 5:6] > 0, previous, now)
    side = now[idx, ally]
    foe = now[idx, enemy]

    def pair(matrix):
        return matrix[idx[:, :, None], ally[:, :, None], enemy[:, None]]

    wall = pair(field["wall"][sel])
    clear = wall & ~pair(field["smoke"][sel])
    angle = degrees(now)
    aim = np.exp(-pair(angle) / 12)
    reverse = np.exp(-pair(angle.transpose(0, 2, 1)) / 12)
    vec = foe[:, None, :, :3] - side[:, :, None, :3]
    dist = np.linalg.norm(vec, axis=3)
    near = np.exp(-dist / 750)
    motion = now[..., :3] - before[..., :3]
    approach = (motion[idx, ally][:, :, None] * vec).sum(3) / dist.clip(1)
    residual = vec + motion[idx, enemy][:, None] - motion[idx, ally][:, :, None]
    yaw, pitch = np.deg2rad(side[..., 3:5]).transpose(2, 0, 1)
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    residual[..., 2] += 45 - 14 * foe[:, None, :, 11] - (64 - 18 * side[:, :, None, 11])
    dot = (facing[:, :, None] * residual).sum(3) / np.linalg.norm(residual, axis=3).clip(1)
    predicted = np.exp(-np.degrees(np.arccos(dot.clip(-1, 1))) / 12)
    # A 15-tick bearing extrapolation with fixed velocity and orientation.
    # This does not infer path reachability or visibility in the future.
    ready = (side[..., 8] > 0) & (side[..., 9] == 0) & ~targets["new"][sel][idx, ally]
    duration = z["x"][sel, 4, :, 14][idx, enemy] * targets["new"][sel][idx, enemy]

    def score(time):
        live = time[:, None, :] > 0
        held = np.minimum(time[:, None, :], 2) / 2
        able = ready[:, :, None]
        open_lane = clear & live

        def peak(v):
            return (v * live).max(2)

        x = np.stack(
            [
                peak(clear * aim * able),
                peak(near * aim * held),
                peak(near * predicted * able),
                peak(near * np.maximum(approach, 0) * aim),
                peak(near * aim * (1 - reverse)),
                peak(near * aim * able * (wall & ~clear)),
                peak(near * able * held),
                peak(near * clear * able),
            ],
            axis=2,
        )
        # Reach on a recipient shared by two ready teammates and number of
        # distinct exposed targets under pressure.
        threat = near * aim * able * live
        support = np.sort(threat, axis=1)[:, -2].max(1)
        stats = np.c_[open_lane.any(1).sum(1), open_lane.any(2).sum(1), (threat.max(1) > 0.1).sum(1), support]
        return x, stats

    return score(duration), score(np.roll(duration, 1, axis=1))


def edges(z, field, targets, sel, x, y):
    """Replace independent target maxima by one candidate per legal pair.

    Unlike selecting the best recipient separately on every feature, each
    edge uses one and the same recipient. A unique directed hit on a fresh
    enemy is observed in training. Candidate rows only depend on eligibility
    at detonation. Sum predicted edge mass by shooter before evaluation.
    """
    who = z["who"][sel]
    eligible = targets["new"][sel] & (who[:, None] // 5 != np.arange(10) // 5)
    g, j = np.nonzero(eligible)
    g, j = np.repeat(g, 5), np.repeat(j, 5)
    rel = np.tile(np.arange(5), len(g) // 5)
    i = who[g] // 5 * 5 + rel
    truth = (y[g] == rel) & (targets["target"][sel[g]] == j)
    np.testing.assert_array_equal(np.bincount(g, truth), y < 5)
    now = z["x"][sel, 3]
    past = z["x"][sel, 1]
    v = now[..., :3] - np.where(past[..., 5:6] > 0, past[..., :3], now[..., :3])
    vec = now[g, j, :3] - now[g, i, :3]
    dist = np.linalg.norm(vec, axis=1)
    closing = (v[g, i] * vec).sum(1) / dist.clip(1)
    retreat = (v[g, j] * vec).sum(1) / dist.clip(1)
    duration = z["x"][sel[g], 4, j, 14]
    near = np.exp(-dist / 800)
    angle = degrees(now)
    aim = np.exp(-angle[g, i, j] / 12)
    rev = np.exp(-angle[g, j, i] / 16)
    clear = field["wall"][sel[g], i, j] & ~field["smoke"][sel[g], i, j]
    raw = x[g, rel].copy()
    assert raw.shape[1] == 24
    raw[:, 9:18] = np.c_[duration, near, near * raw[:, 5], aim, rev, aim * near, clear, aim * clear, rev * clear]
    raw[:, 19:21] = np.c_[closing.clip(-140, 140), (np.maximum(closing, 0) * near).clip(0, 140)]
    victim = np.c_[
        now[g, j, 5], now[g, j, 7], np.linalg.norm(v[g, j], axis=1), retreat, np.log1p(targets["prior"][sel[g], j])
    ]
    return g, rel, truth[:, None], raw, np.c_[raw, victim]


def pair_fit(data, a, b, expanded=False):
    g, rel, target, x, plus = data["edges"]
    held = b[g]
    edge = joint_fit(plus if expanded else x, target, g, a, b).ravel()
    score = np.zeros((b.sum(), 5))
    np.add.at(score, ((b.cumsum() - 1)[g[held]], rel[held]), edge)
    return np.c_[score, 1 - score.sum(1)]


def load():
    def read(name):
        with np.load(OUT / (name + "-local.npz")) as bank:
            return dict(bank)

    z = read("popgrid")
    targets = read("popfire-targets")
    field = read("popfield")
    for k in ("r", "tick"):
        np.testing.assert_array_equal(z[k], targets[k])
        np.testing.assert_array_equal(z[k], field[k])
    sel, forms, mask, _ = fire_design(z, targets, field)
    r = z["r"][sel]
    tick = z["tick"][sel]
    np.testing.assert_array_equal(np.lexsort((tick, r)), np.arange(len(r)))
    who = z["who"][sel]
    actual = targets["helper"][sel]
    pos = actual >= 0
    assert np.all(who[pos] // 5 == actual[pos] // 5)
    y = np.where(pos, actual % 5, 5)
    base = forms["full"].astype(float)
    (o, stat), (w, wrong) = opportunity(z, field, targets, sel)

    def pool(v):
        return np.c_[v.mean(1), v.max(1)]

    data = dict(
        joint=base,
        gate=pool(base),
        opportunity=np.c_[pool(base), pool(o), stat],
        wrong=np.c_[pool(base), pool(w), wrong],
        roles=np.concatenate([base, o], axis=2),
    )
    data["edges"] = edges(z, field, targets, sel, base, y)
    data["lean"] = np.c_[base[:, 0, [1, 2, 8, 9]], base[:, :, [10, 14, 16, 17, 20, 21]].max(1), stat[:, 3]]
    activity = all_opponents(z, field, targets, sel)
    data.update(
        contact=np.c_[base.mean(1)[:, [1, 2, 3, 4]], activity],
        fight=np.c_[pool(base), activity],
        any_hit=targets["delay"][sel] <= 128,
    )
    assert not (pos & ~data["any_hit"]).any()
    meta = dict(
        sel=sel,
        r=r,
        tick=tick,
        y=y,
        delay=targets["reply"][sel],
        single=base[:, 0, 8] == 1,
        quiet=mask["quiet"],
        open=mask["open_line"],
        who=who,
        emit=targets["emit"][sel, :, 0],
    )
    return data, meta


def conditional(x, y, a, b):
    """Independent five-way conditional rank fit. Positives filter training only."""
    train = x[a].reshape(-1, x.shape[2])
    mu, sd = train.mean(0), train.std(0).clip(0.05)
    v = ((x - mu) / sd).clip(-5, 5)
    keep = a & (y < 5)
    design = v[keep]
    target = np.eye(5)[y[keep]]

    def loss(beta):
        raw = design @ beta
        obj = logsumexp(raw, axis=1).sum() - (raw * target).sum() + 25 * (beta @ beta)
        grad = np.einsum("ij,ijk->k", softmax(raw, axis=1) - target, design)
        return obj, grad + 50 * beta

    fit = minimize(loss, np.zeros(v.shape[2]), jac=True, method="L-BFGS-B")
    assert fit.success, fit.message
    return softmax(v[b] @ fit.x, axis=1)


def gate(x, y, a, b):
    train = x[a]
    v = ((x - train.mean(0)) / train.std(0).clip(0.05)).clip(-5, 5)
    model = LogisticRegression(C=0.02, max_iter=200).fit(v[a], y[a] < 5)
    assert model.n_iter_.max() < 200
    return model.predict_proba(v[b])[:, 1]


def compose(event, rank):
    return np.column_stack([event[:, None] * rank, 1 - event])


def parts(p):
    q = p[:, :5].sum(1)
    return q, p[:, :5] / q[:, None]


def soft_gate(x, y, a, b):
    """Fit only the binary outcome while preserving the joint gate family.

    The joint event log-odds is logsumexp over the five player logits.
    This version fits the same features and ridge penalty without using
    which player produced a positive. The gate need not be convex, so fix
    the initialization to equal shares of the training prevalence.
    """
    train = x[a].reshape(-1, x.shape[2])
    mu, sd = train.mean(0), train.std(0).clip(0.05)
    v = ((x - mu) / sd).clip(-5, 5)
    design = v[a]
    truth = y[a] < 5
    initial = np.zeros(x.shape[2] + 1)
    initial[0] = logit(truth.mean()) - np.log(5)

    def loss(coef):
        scores = design @ coef[1:] + coef[0]
        logits = logsumexp(scores, axis=1)
        objective = (np.logaddexp(0, logits) - truth * logits).sum() + 25 * (coef[1:] @ coef[1:])
        err = expit(logits) - truth
        weighted = err[:, None] * softmax(scores, axis=1)
        grad = np.r_[err.sum(), np.einsum("ij,ijk->k", weighted, design) + 50 * coef[1:]]
        return objective, grad

    fit = minimize(loss, initial, jac=True, method="L-BFGS-B")
    assert fit.success
    return expit(logsumexp(v[b] @ fit.x[1:] + fit.x[0], axis=1))


def all_opponents(z, field, targets, sel):
    # Exposure of all living players. Neither side is restricted to the
    # recipients. Summaries refer to throwing and opposing team order.
    now = z["x"][sel, 3]
    eye = now[..., :3]
    gap = np.linalg.norm(eye[:, :, None] - eye[:, None], axis=-1)
    enemy = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    near = np.exp(-gap / 700) * enemy
    line = field["wall"][sel] & ~field["smoke"][sel] & enemy
    aim = np.exp(-degrees(now) / 14)
    ready = ((now[..., 8] > 0) & (now[..., 9] == 0))[:, :, None]
    team = (z["who"][sel] // 5)[:, None]
    side = (team + np.arange(2)) % 2

    def best(v):
        return v.reshape(len(v), 2, 50).max(2)[np.arange(len(v))[:, None], side]

    def total(v):
        return v.reshape(len(v), 2, -1).sum(2)[np.arange(len(v))[:, None], side]

    return np.c_[
        best(near)[:, 0],
        best(near * aim),
        best(line * aim),
        best(line * aim * ready),
        total(line),
        total(targets["prior"][sel, :, 0]),
        total(targets["prior"][sel, :, 1]),
    ]


def raw(data, y, a, b, extra=False):
    x = data["joint"]
    g = np.repeat(np.arange(len(y)), 5)
    label = np.eye(6)[y, :5].reshape(-1, 1)

    def joint(v):
        score = joint_fit(v.reshape(len(g), -1), label, g, a, b).reshape(-1, 5)
        return np.c_[score, 1 - score.sum(1)]

    baseline = joint(x)
    p, rank = parts(baseline)
    rate = gate(data["gate"], y, a, b)
    which = conditional(x, y, a, b)
    opportunity = gate(data["opportunity"], y, a, b)
    enriched = conditional(data["roles"], y, a, b)
    soft = soft_gate(x, y, a, b)
    # Two-stage event frequency. Any opposing hit is a superset of the
    # target event. Only training rows are filtered by realized contact.
    fight = gate(data["contact"], np.where(data["any_hit"], 0, 5), a, b)
    converts = gate(data["fight"], y, a & data["any_hit"], b)
    output = dict(
        joint=baseline,
        split=compose(rate, which),
        chance=compose(opportunity, enriched),
        soft=compose(soft, which),
        factor=compose(fight * converts, which),
    )
    output.update(lean=compose(gate(data["lean"], y, a, b), which), edge=pair_fit(data, a, b))
    if extra:
        er, eq = parts(output["edge"])
        output.update(edge_plus=pair_fit(data, a, b, True), edge_rate=compose(er, rank), edge_rank=compose(p, eq))
        output.update(
            direct=compose(gate(data["fight"], y, a, b), which),
            soft_only=compose(soft, rank),
            rate_only=compose(rate, rank),
            rank_only=compose(p, which),
            gate_plus=compose(opportunity, which),
            joint_plus=joint(data["roles"]),
            wrong=compose(gate(data["wrong"], y, a, b), enriched),
        )
    return output


def calibration(y, p, held):
    """Platt gate and one conditional inverse temperature.

    Penalize deviation from the uncalibrated map, avoiding infinite
    temperatures in small positive samples. Both slopes are positive.
    """
    rate, rank = parts(p)
    hit = y < 5
    target = np.eye(6)[y[hit], :5]
    z = logit(rate.clip(1e-8, 1 - 1e-8))
    lq = np.log(rank[hit].clip(1e-12))
    center = np.array([0.0, 1.0, 1.0])
    ridge = np.array([3.0, 5.0, 5.0])

    def loss(beta):
        linear = beta[0] + beta[1] * z
        score = beta[2] * lq
        residual = ridge * (beta - center)
        value = (np.logaddexp(0, linear) - linear * hit).sum()
        value += logsumexp(score, axis=1).sum() - (score * target).sum()
        value += 0.5 * residual @ (beta - center)
        err = expit(linear) - hit
        grad = np.array([err.sum(), err @ z, ((softmax(score, axis=1) - target) * lq).sum()])
        return value, grad + residual

    fit = minimize(loss, center, jac=True, method="L-BFGS-B", bounds=[(None, None), (0.1, 4), (0.1, 4)])
    assert fit.success
    intercept, slope, temp = fit.x
    q, name = parts(held)
    return compose(
        expit(intercept + slope * logit(q.clip(1e-8, 1 - 1e-8))), softmax(temp * np.log(name.clip(1e-12)), axis=1)
    )


def rank_pooled(x, y, inner, held, a, b):
    """Can a likely shooter's actual opportunity predict a follow-up?

    Use cross-fitted *conditional* player weights for every gate training
    row, including no events. Predict held rows with the conditional rank
    fit on all outer training positives. Aligned and cyclically reassigned
    summaries weight identical observations on the identical risk set.
    """
    p = np.zeros((len(y), 5))
    p[a] = parts(inner[a])[1]
    p[b] = parts(held)[1]
    common = np.c_[x.mean(1), p.max(1), (p * p).sum(1)]
    output = {}
    weighted = np.einsum("ij,ijk->ik", p, x)
    rotated = np.einsum("ij,ijk->ik", np.roll(p, 1, axis=1), x)
    lead = x[np.arange(len(x)), p.argmax(1)]
    mean = x.mean(1)
    for key, design in dict(
        mean=mean,
        concentration=common,
        concentrated_max=np.c_[common, x.max(1)],
        guided=np.c_[common, weighted],
        misguided=np.c_[common, rotated],
        leader=np.c_[common, lead],
        weighted=np.c_[mean, weighted],
    ).items():
        output[key] = compose(gate(design, y, a, b), p[b])
    return output


def refit(d, n, data, meta, split):
    r, y = meta["r"], meta["y"]
    use = (r >= n) == (split == "extra")
    series = d.series.to_numpy()[r]
    out = {}
    covered = np.zeros(len(r), int)
    for a, b in sets(d, n, r, split):
        covered[b] += 1
        tr = np.flatnonzero(a)
        assert not set(series[a]) & set(series[b])
        inner = {}
        seen = np.zeros(len(r), int)
        for _, ix in GroupKFold(n_splits=3).split(tr, groups=series[a]):
            val = np.zeros_like(a)
            val[tr[ix]] = True
            train = a & ~val
            assert not set(series[val]) & set(series[train])
            for key, p in raw(data, y, train, val).items():
                inner.setdefault(key, np.zeros((len(r), 6)))[val] = p
            seen[val] += 1
        np.testing.assert_array_equal(seen, a)
        predictions = raw(data, y, a, b, True)
        predictions.update(rank_pooled(data["joint"], y, inner["split"], predictions["split"], a, b))
        for key, p in inner.items():
            predictions[key + "_cal"] = calibration(y[a], p[a], predictions[key])
        predictions["guided_temp"] = compose(parts(predictions["guided"])[0], parts(predictions["split_cal"])[1])
        for key, p in predictions.items():
            out.setdefault(key, np.full((len(r), 6), np.nan))[b] = p
    np.testing.assert_array_equal(covered, use)
    result = {k: v[use] for k, v in out.items()}
    for v in result.values():
        assert np.isfinite(v).all() and (v >= 0).all()
        np.testing.assert_allclose(v.sum(1), 1)
    with np.load(OUT / f"popfire-{split}-local.npz") as z:
        for k in ("sel", "r", "tick"):
            np.testing.assert_array_equal(meta[k][use], z[k])
        np.testing.assert_allclose(result["joint"], z["full"], rtol=1e-7, atol=1e-8)
    return result, {k: v[use] for k, v in meta.items()}


def summaries(d, split, pred, m):
    y, r, delay = m["y"], m["r"], m["delay"]
    concentration = parts(pred["split"])[1].max(1)
    scopes = dict(
        all=np.ones(len(y), bool),
        first=np.r_[True, r[1:] != r[:-1]],
        quiet=m["quiet"],
        blocked=~m["open"],
        clear=m["open"],
        multiple=~m["single"],
        top_lt50=concentration < 0.5,
        top_50_80=(concentration >= 0.5) & (concentration < 0.8),
        top_ge80=concentration >= 0.8,
    )
    keep = {
        "joint",
        "split",
        "joint_cal",
        "split_cal",
        "soft",
        "edge",
        "guided",
        "misguided",
        "concentration",
        "weighted",
        "guided_temp",
    }
    for scope, ix in scopes.items():
        hit = y[ix] < 5
        truth = np.eye(6)[y[ix]]
        diff = setup(d, r[ix])
        diff_hit = setup(d, r[ix][hit])
        losses = {}
        for name, p in pred.items():
            if scope.startswith("top_") and name not in {"joint", "split", "guided", "concentration"}:
                continue
            if scope != "all" and name not in keep:
                continue
            prob, rank = parts(p[ix])
            loss = np.square(p[ix] - truth).sum(1)
            gate_loss = np.square(prob - hit)
            rank_loss = np.square(rank[hit] - truth[hit, :5]).sum(1)
            losses[name] = loss, gate_loss, rank_loss
            joint, jgate, jrank = losses["joint"]
            guide = diff(loss - np.square(pred["guided"][ix] - truth).sum(1))
            comparison = {}
            ref = {
                "concentration": "mean",
                "concentrated_max": "split",
                "guided": "weighted",
                "guided_temp": "guided",
                "soft": "split",
                "edge_plus": "edge",
                "chance": "wrong",
                "factor": "direct",
            }.get(name)
            if ref:
                paired = diff(np.square(pred[ref][ix] - truth).sum(1) - loss)
                comparison = dict(
                    reference=ref, paired_gain=paired["gain"], paired_low=paired["low"], paired_high=paired["high"]
                )
            sub = diff(jgate - gate_loss)
            cond = diff_hit(jrank - rank_loss)
            yield dict(
                split=split,
                scope=scope,
                model=name,
                n=len(hit),
                rounds=len(np.unique(r[ix])),
                hits=hit.sum(),
                rate=hit.mean(),
                prob=prob.mean(),
                brier=loss.mean(),
                **diff(joint - loss),
                **comparison,
                guide_gain=guide["gain"],
                guide_low=guide["low"],
                guide_high=guide["high"],
                gate=gate_loss.mean(),
                gate_low=sub["low"],
                gate_high=sub["high"],
                rank=rank_loss.mean(),
                rank_low=cond["low"],
                rank_high=cond["high"],
                right=(rank.argmax(1) == y[ix]).sum(),
                top=rank[hit].max(1).mean(),
            )
    # Compare correct calls per eligible round, assigning zero to abstentions.
    rounds = np.unique(r)
    diff = setup(d, rounds)
    for cutoff in (0.10, 0.25, 0.50):
        for name, p in pred.items():
            if name not in keep:
                continue
            scores = p[:, :5]
            top = scores.max(1)
            chosen = scores.argmax(1)
            fire = m["emit"][np.arange(len(y)), chosen + (m["who"] // 5) * 5]
            pool = np.flatnonzero(top >= cutoff)
            ix = pool[np.unique(r[pool], return_index=True)[1]]
            good = ix[y[ix] == chosen[ix]]
            win = np.isin(rounds, r[good]).astype(float)
            if name == "joint":
                base = win
            gain = diff(win - base)
            yield dict(
                split=split,
                scope="call",
                model=name,
                cutoff=cutoff,
                rounds=len(rounds),
                calls=len(ix),
                coverage=len(ix) / len(rounds),
                correct=len(good),
                false=len(ix) - len(good),
                no_unique=(y[ix] == 5).sum(),
                wrong_actor=(y[ix] != 5).sum() - len(good),
                half=(delay[good] >= 32).sum(),
                second=(delay[good] >= 64).sum(),
                before_shot=((fire[good] >= 32) & (fire[good] <= delay[good])).sum(),
                rate=len(good) / len(ix) if len(ix) else np.nan,
                prob=top[ix].mean() if len(ix) else np.nan,
                correct_gain=gain["gain"],
                call_low=gain["low"],
                call_high=gain["high"],
            )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data, meta = load()
    rows = []
    for split in ("maps", "teams", "extra"):
        pred, m = refit(d, n, data, meta, split)
        rows.extend(summaries(d, split, pred, m))
    report = pd.DataFrame(rows)
    previous = pd.read_csv(OUT / "popcall.csv")
    key = ["split", "cutoff"]
    cols = ["rounds", "calls", "correct", "false", "wrong_actor", "no_unique", "half", "second", "before_shot"]
    prior = previous.query("scope=='all'").set_index(key)
    actual = report.query("scope=='call' and model=='joint'").set_index(key)
    np.testing.assert_array_equal(actual[cols], prior.loc[actual.index, cols])
    report.round(7).to_csv(OUT / "popsplit.csv", index=False)
    print(
        report.query("scope=='all'")[["split", "model", "brier", "gain", "low", "high", "gate", "rank", "right"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
