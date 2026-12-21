"""A third gun joining a reciprocal engagement. Development replays only.

A subject i and opponent j exchange their first personal firearm damage
within three seconds of a regular preplant pause. Either can initiate;
prismmatch16 resolves equal ticks. For each orientation of each match,
ask whether a different teammate h of j kills i with a firearm in the
following two seconds. Require the helper to survive the kill tick and
keep all negatives including early round endings. Record whether j had
already been killed directly by i. This is a sequence, not intent.

At the pause the pair is unknown. Integrate the conditional helper law
against strict prismmatch marginals. The busy variant fits a term for h
also having a separate match, using outcomes in training only. Forecast
by integrating all legal assignments, never selecting on a future pair.
Contact time, actual shooter and future pose are absent from predictors.

Distance includes power, current gear, firing and pair sight as in
braidcover16. Face adds helper sight/aim and contact. Wrong cycles that
block among live helpers. Motion adds velocity and projected openings,
and reverse reverses velocity. Team adds common-target path agreement
and movement relative to sound proxies, full adds angular separation.

Busy integrates legal assignments. Shift reassigns occupied helpers.
Hard makes occupation a disqualification, empty assumes none occupied.
Mass imposes busy's event probability per candidate pair but preserves
empty's helper shares. Shares does the opposite. These two tests
separate probability calibration from identifying the responder.
Window and subject rescale empty probabilities to reproduce the
expected total number of events at a pause, or for one subject
respectively, preserving empty's identity shares within each group.

Known_pair scores the true match and orientation with five outcomes
(four helper slots, or none). Advance scores all live targets with 21
outcomes (five contacts times four helper slots, or none). Top metrics
use only actual successes for identity accuracy. All other comparisons
use summed Brier. Positive gains favor the second model. Bootstrap
intervals resample series or tournaments keeping fits fixed. First alarms
are unconditional and once per round per rule, using the most likely
named triple or target. Strict training folds exclude teams, event and
map. Outcomes are replay associations, not proof of an attempted save.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from braidcover16 import HELP, design, inputs, norm
from commitstrict16 import compare
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from prismmatch16 import MATCH, law, truth
from reticleevent16 import data
from scipy.sparse import csr_matrix
from scipy.special import softmax
from triggerrank16 import fit
from volleyfirst16 import folds

EDGE = np.where(I < 5, 5 * I + J % 5, 5 * J + I % 5)
BACK = 5 * J + I % 5
MASK = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)


def occupied(p):
    pairs = p.reshape(-1, 5, 5)
    return np.column_stack([pairs.any(2), pairs.any(1)])


def labels(t):
    y, _, tied = truth(t)
    r = t["r"]
    row, e = np.where(y[:, EDGE])
    i, j = I[e], J[e]
    helper = HELP[e]
    a = t["hurt"][row, e]
    b = t["hurt"][row, BACK[e]]
    start = np.minimum(a, b)
    assert (start <= 192).all()
    with np.load(OUT / "outcomes-local.npz") as z:
        when = z["when"][r]
        killer = z["who"][r]
    when = np.where(when > 0, when, 321)
    # Qualify a gun kill with the exact event type; avoid inferring it
    # from an earlier gun hit by the same player.
    return dict(row=row, e=e, i=i, j=j, helper=helper, start=start, a=a, b=b, killer=killer, when=when, y=y, tied=tied)


def outcomes(d, t):
    z = labels(t)
    r = t["r"]
    row, i, j, h, start, death, who = [z[k] for k in ("row", "i", "j", "helper", "start", "when", "killer")]
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[(log[:, 5] == 1) & (log[:, 4] == 1) & (log[:, 2] >= 0) & (log[:, 3] >= 0)]
    gun = np.zeros((len(d), 10), bool)
    lag = np.zeros_like(gun, dtype=int)
    for (series, name), idx in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{name}.npz")["rounds"]
        for rnd, part in d.iloc[idx].groupby("round").indices.items():
            u = idx[part]
            tick = bounds[rnd - 1, 0] + 64 * d.seconds.to_numpy()[u]
            a, b = np.searchsorted(log[:, 0], [u.min(), u.min() + 1])
            hit = log[a:b]
            dt = hit[:, 1] - tick[:, None]
            m, v = np.where((dt > 0) & (dt <= 320))
            gun[u[m], hit[v, 3]] = True
            lag[u[m], hit[v, 3]] = dt[m, v]
    gun = gun[r]
    np.testing.assert_array_equal(lag[r][gun], death[gun])
    end = death[row, i]
    killer = who[row, i]
    success = (
        (end > start)
        & (end <= start + 128)
        & (killer != j)
        & (killer >= 0)
        & (killer // 5 == j // 5)
        & gun[row, i]
        & (death[row, killer] > end)
    )
    onehot = (h == killer[:, None]) & success[:, None]
    assert np.array_equal(onehot.sum(1), success)
    response = np.column_stack([onehot, ~success])
    direct = (who[row, j] == i) & (death[row, j] >= start) & (death[row, j] < end) & gun[row, j]
    paired = occupied(z["y"])[row[:, None], h]
    help_edge = 5 * h + i[:, None] % 5
    secondary = t["hurt"][row[:, None], help_edge]
    earliest = secondary.min(1)
    first = success & (earliest == end)
    discharge = t["shots"][row, killer]
    z.update(
        success=success,
        response=response,
        trade=success & direct,
        alive=success & (death[row, j] > end),
        first=first,
        prior=success & (discharge <= start),
        late=success & (end - start > 32),
        lead=success & (start >= 64),
        separate=paired,
        timing=end,
        end=end,
        paired=success & occupied(z["y"])[row, killer],
        danger=(earliest > start) & (earliest <= start + 128),
    )
    print(
        "pairs, subjects, success, trade, alive, matched helper",
        len(row) // 2,
        len(row),
        success.sum(),
        z["trade"].sum(),
        z["alive"].sum(),
        z["paired"].sum(),
        flush=True,
    )
    return z


def gather(h, t):
    g = inputs(h, t)
    paths = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    # Mean fraction clear across the observer's actions, holding
    # target trajectory and time fixed.
    g["open"] = paths[t["r"], :, 0].mean(3, dtype=np.float32)
    np.testing.assert_array_equal(
        paths[t["r"], :, 0, :, 1, 1].any(2) * g["live"][:, I] * g["live"][:, J], g["forward"][:, :, 0]
    )
    return g


def exposure(g, row, e):
    valid, m = design(g, row, e)
    r = row[:, None]
    i, j = I[e, None], J[e, None]
    h = HELP[e]
    edge = 5 * h + i % 5
    peer = g["pose"][r, j]
    target = g["pose"][r, i]
    ally = g["pose"][r, h]
    first = peer - target
    second = ally - target
    width = 1 - (first * second).sum(2) / (norm(first) * norm(second)).clip(min=1)
    path = g["open"]
    start = path[r, BACK[e, None]]
    partner = path[r, edge]
    stagger = (start[:, :, :2] * partner[:, :, 1:]).mean((2, 3))
    same = (start * partner).mean((2, 3))
    marginal = start.mean((2, 3)) * partner.mean((2, 3))
    q = g["state"][r, edge]
    a = g["state"][r, BACK[e, None]]
    side = g["cue"][r, edge]
    reach = partner.mean((2, 3))
    aim = q[:, :, 2]
    clear = q[:, :, 9]

    def pack(*v):
        return np.pad(np.stack(np.broadcast_arrays(*v), axis=2).astype("f"), ((0, 0), (0, 1), (0, 0)))

    shared = pack(
        stagger,
        same,
        marginal,
        reach,
        reach * aim,
        q[:, :, 16] * clear * aim,
        a[:, :, 2] * aim,
        side[:, :, 9],
        side[:, :, 10],
        side[:, :, 11],
    )
    angle = pack(width, width * aim, width * reach, width * same, width * clear)

    def append(x, y):
        return np.concatenate([x, y], axis=2)

    team = append(m["motion"], shared)
    main = append(team, angle)
    return valid, dict(
        distance=m["distance"],
        face=m["angle"],
        wrong=m["wrong"],
        motion=m["motion"],
        reverse=m["reverse"],
        team=team,
        full=main,
    )


def train(d, t, g, z):
    r = t["r"]
    row, e = z["row"], z["e"]
    valid, mat = exposure(g, row, e)
    busy = np.pad(z["separate"][:, :, None], ((0, 0), (0, 1), (0, 0)))
    mat["busy"] = np.concatenate([mat["full"], busy], axis=2)
    target = z["response"]
    assert not (target & ~valid).any()
    _, groups = folds(d, r, len(load_forecasts()[0]), "strict")

    def compute(key):
        x = mat[key]
        beta = np.full((len(r), x.shape[2]), np.nan)
        for a, b in groups:
            use = a[row]
            beta[b] = fit(x[use], valid[use], target[use])
        assert np.isfinite(beta).all()
        print("fit", key, flush=True)
        return key, beta

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(compute, mat))


def posterior(t):
    with np.load(OUT / "prismmatch-strict-scores-local.npz") as z:
        np.testing.assert_array_equal(z["r"], t["r"])
        valid = z["valid"]
        score = z["joint"]
        reference = z["joint_prob"][:, EDGE]
    # Compress 1,546 assignments to the 16 possible masks on the
    # four other teammates for each of the 50 focal orientations.
    u, e = np.where(MATCH[:, EDGE])
    code = occupied(MATCH)[u[:, None], HELP[e]] @ (2 ** np.arange(4))
    mix = csr_matrix((np.ones(len(e)), (u, 16 * e + code)), shape=(len(MATCH), 50 * 16))
    latent = np.zeros((len(score), 50, 16), dtype="f")
    for low in range(0, len(score), 512):
        at = slice(low, low + 512)
        q = law(score[at], valid[at])
        latent[at] = (mix.T @ q.T).T.reshape(-1, 50, 16)
    np.testing.assert_allclose(latent.sum(2), reference, atol=1e-6)
    return latent


def integrate(g, t, coef):
    post = posterior(t)
    n = len(t["r"])
    pair = post.sum(2)
    row, edge = np.where(pair > 0)
    result = {k: np.zeros((n, 50, 4), dtype="f") for k in [*coef, "shift", "hard", "empty", "mass", "shares"]}
    for start in range(0, len(edge), 11000):
        at = slice(start, start + 11000)
        q, e = row[at], edge[at]
        valid, mat = exposure(g, q, e)
        for name, x in mat.items():
            score = np.einsum("ijk,ik->ij", x, coef[name][q])
            result[name][q, e] = softmax(np.where(valid, score, -np.inf), axis=1)[:, :4] * pair[q, e, None]
        beta = coef["busy"][q]
        score = np.einsum("ijk,ik->ij", mat["full"], beta[:, :-1])
        weights = np.exp(score[:, :4]) * valid[:, :4]
        mask = valid[:, :4]
        perm = np.broadcast_to(np.arange(4), mask.shape).copy()
        for lag in (3, 2, 1):
            alt = (np.arange(4) + lag) % 4
            perm = np.where(mask[:, alt], alt, perm)
        shift = MASK[:, perm].transpose(1, 0, 2)
        for name, pattern in [("busy", MASK[None]), ("shift", shift), ("hard", None), ("empty", 0.0)]:
            # Hard excludes helpers that are occupied. Empty uses the
            # same trained coefficients but assumes all are unoccupied.
            factor = 1 - MASK if pattern is None else np.exp(beta[:, None, -1, None] * pattern)
            raw = weights[:, None, :] * factor
            prob = raw / (1 + raw.sum(2, keepdims=True))
            result[name][q, e] = np.einsum("ij,ijk->ik", post[q, e], prob)
        for key, amount, source in [("mass", "busy", "empty"), ("shares", "empty", "busy")]:
            total = result[amount][q, e].sum(1, keepdims=True)
            raw = result[source][q, e]
            result[key][q, e] = total * raw / raw.sum(1, keepdims=True).clip(min=1e-30)
    for name, units in [("window", 1), ("subject", 10)]:
        mass = result["busy"].reshape(n, units, -1).sum(2, keepdims=True)
        raw = result["empty"].reshape(n, units, -1)
        adjusted = raw * mass / raw.sum(2, keepdims=True).clip(min=1e-30)
        result[name] = adjusted.reshape(n, 50, 4)
    return pair, result


def score(d, t, g, z, pair, risk):
    row, e = z["row"], z["e"]
    r = t["r"]
    n = len(r)
    outcome = z["success"]
    target = z["response"]
    live = g["live"]
    truth = np.zeros((n, 50, 4), bool)
    truth[row, e] = target[:, :4]
    happened = truth.reshape(n, 10, 20).any(2)
    assert int(happened.sum()) == outcome.sum()

    # Every subject has at most one matched opponent, and therefore
    # at most one initiating pair and helper. Compare 21 classes per
    # living subject (20 ordered opponent-helper options plus none).
    def measures(q, v):
        m = q.sum(-1)
        yes = v.any(-1)
        return dict(
            any=(m - yes) ** 2, identity=((q - v) ** 2).sum(-1) + (m - yes) ** 2, top=v[np.arange(len(q)), q.argmax(-1)]
        )

    active, person = np.where(live)
    cond = {}
    ahead = {}
    for key, prob in risk.items():
        q = prob[row, e].astype(float) / pair[row, e, None]
        # Occupancy can only suppress a helper's chance relative to empty.
        assert (q.sum(1) < 1.000001).all()
        cond[key] = measures(q, target[:, :4])
        a = prob.reshape(n, 10, 20)[active, person].astype(float)
        y = truth.reshape(n, 10, 20)[active, person]
        assert (a.sum(1) < 1.000001).all()
        ahead[key] = measures(a, y)
        print(
            key,
            cond[key]["identity"].mean(),
            cond[key]["top"].sum(),
            ahead[key]["identity"].mean(),
            ahead[key]["top"].sum(),
            flush=True,
        )
    records = []
    contrasts = [
        ("distance", "motion"),
        ("face", "motion"),
        ("reverse", "motion"),
        ("wrong", "face"),
        ("team", "full"),
        ("motion", "full"),
        ("full", "busy"),
        ("motion", "busy"),
        ("distance", "busy"),
        ("shift", "busy"),
        ("hard", "busy"),
        ("empty", "busy"),
        ("mass", "busy"),
        ("shares", "busy"),
        ("window", "busy"),
        ("subject", "busy"),
    ]
    for level, metrics, clock, events in [
        ("known_pair", cond, row, outcome),
        ("advance", ahead, active, happened[active, person]),
    ]:
        fr = d.iloc[r[clock]].reset_index(drop=True)
        masks = dict(all=clock >= 0, untied=~z["tied"][clock])
        if level == "known_pair":
            masks.update(early=z["start"] < 64, late=z["start"] >= 64, choice=live[row[:, None], HELP[e]].sum(1) >= 2)
        else:
            masks["likely"] = pair.reshape(n, 10, 5)[active, person].sum(1) >= 0.3
        for scope, select in masks.items():
            for name in ("identity", "any", "top"):
                if scope != "all" and name != "identity":
                    continue
                use = select & events if name == "top" else select
                # Reduce to sums by series for clustered paired intervals.
                part = fr[use]
                for ref, key in contrasts if scope == "all" else [("distance", "motion"), ("full", "busy")]:
                    if level == "known_pair" and ref in ("window", "subject"):
                        continue
                    a = metrics[ref][name][use].astype(float)
                    b = metrics[key][name][use].astype(float)
                    diff = b - a if name == "top" else a - b
                    # Series and event intervals preserve weights. Group
                    # by series and map to leave each map out accurately.
                    codes = part.groupby(["series", "map"], sort=False).ngroup().to_numpy()
                    ids = np.unique(codes, return_index=True)[1]
                    weights = np.bincount(codes)
                    effect = np.bincount(codes, diff) / weights
                    records.append(
                        dict(
                            section=level,
                            scope=scope,
                            metric=name,
                            n=len(diff),
                            hits=events[use].sum(),
                            reference=ref,
                            model=key,
                            base=a.mean(),
                            score=b.mean(),
                            gain=diff.mean(),
                            **compare(part.iloc[ids], effect, weights / weights.sum()),
                        )
                    )
    return records, truth


def summaries(d, t, z, risk, truth):
    rows = []
    r = t["r"]
    fr = d.iloc[r].reset_index(drop=True)
    group = fr.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = fr.seconds.to_numpy()
    n = len(r)
    src = z["row"]
    edge = z["e"]
    occ = z["separate"]
    yes = z["success"]
    direct = z["a"] < z["b"]
    by = z["a"] > z["b"]
    # Actual other matches are diagnostics here; none gate alerts.
    first = np.full((n, 10), 999, int)
    first[src, I[edge]] = z["start"]
    slot = z["killer"][src, I[edge]]
    matched_first = z["paired"] & (first[src, slot] < z["start"])
    for key, select in dict(
        all=src >= 0,
        untied=~z["tied"][src],
        initiated=direct,
        received=by,
        simultaneous=~(direct | by),
        early=z["start"] < 64,
        late=z["start"] >= 64,
        other_match=occ.any(1),
        no_other=~occ.any(1),
    ).items():
        idx = select & yes
        lag = (z["end"] - z["start"])[idx]
        rows.append(
            dict(
                section="sequence",
                scope=key,
                n=select.sum(),
                hits=idx.sum(),
                damage=(z["danger"] & select).sum(),
                traded=z["trade"][idx].sum(),
                partner_alive=z["alive"][idx].sum(),
                other_match=z["paired"][idx].sum(),
                matched_before=matched_first[idx].sum(),
                help_fired_before_or_at=z["prior"][idx].sum(),
                first_external_hit_fatal=z["first"][idx].sum(),
                after_half=z["late"][idx].sum(),
                lag_ticks=np.median(lag) if len(lag) else np.nan,
            )
        )
    hit = np.zeros((n, 50), bool)
    lead = np.zeros_like(hit, dtype=int)
    end = np.zeros_like(lead)
    trade = np.zeros_like(hit)
    hit[src, edge] = yes
    lead[src, edge] = z["start"]
    end[src, edge] = z["end"]
    trade[src, edge] = z["trade"]
    for key in ("distance", "motion", "full", "busy", "shift", "hard"):
        pred = risk[key]
        for metric, v in [("named", pred.reshape(n, -1)), ("target", pred.reshape(n, 10, 20).sum(2))]:
            name = v.argmax(1)
            score = v.max(1)
            if metric == "named":
                e = name // 4
                ok = truth.reshape(n, -1)[np.arange(n), name]
            else:
                ok = hit.reshape(n, 10, 5)[np.arange(n), name].any(1)
                e = 5 * name + hit.reshape(n, 10, 5)[np.arange(n), name].argmax(1)
            for cutoff in (0.03, 0.05, 0.1, 0.15):
                u = np.flatnonzero(score >= cutoff)
                u = u[np.lexsort((sec[u], group[u]))]
                a = u[np.unique(group[u], return_index=True)[1]]
                picks = a[ok[a]]
                st = lead[picks, e[picks]]
                late = end[picks, e[picks]]
                rows.append(
                    dict(
                        section="first_alarm",
                        model=key,
                        metric=metric,
                        threshold=cutoff,
                        n=len(a),
                        hits=len(picks),
                        expected=score[a].sum(),
                        precision=ok[a].mean(),
                        traded=trade[picks, e[picks]].sum(),
                        first1s=(st >= 64).sum(),
                        response1s=(late >= 64).sum(),
                        wrong_identity=(~ok[a] & hit[a].any(1)).sum(),
                        no_event=(~hit[a].any(1)).sum(),
                        rounds=np.unique(group).size,
                        eligible_rounds=np.unique(group[hit.any(1)]).size,
                    )
                )
                if key == "busy" and cutoff == 0.05 and metric == "named":
                    eligible = picks[st >= 64]
                    if len(eligible):
                        b = eligible[score[eligible].argmax()]
                        print(
                            "example",
                            fr.iloc[b][["series", "demo", "round", "seconds"]].tolist(),
                            I[e[b]],
                            J[e[b]],
                            HELP[e[b], name[b] % 4],
                            score[b],
                            lead[b, e[b]],
                            end[b, e[b]],
                        )
    return rows


def main():
    d, h = development()[:2]
    t = data()
    z = outcomes(d, t)
    g = gather(h, t)
    coef = train(d, t, g, z)
    pair, risk = integrate(g, t, coef)
    records, hits = score(d, t, g, z, pair, risk)
    records += summaries(d, t, z, risk, hits)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "latticehelp.csv", index=False, float_format="%.10g")
    print(
        df.query('scope=="all" and metric=="identity" and section=="advance"')[
            ["reference", "model", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )
    print(
        df.query('model=="busy" and section=="first_alarm"')[
            ["metric", "threshold", "n", "hits", "expected", "first1s", "response1s"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
