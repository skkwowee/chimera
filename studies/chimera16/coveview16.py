"""Does a quiet player's step warning predict initiative or only contact?

Development only. At ordinary preplant clocks retain each quiet living
observer (no sampled potential sight of enemies, HP decline or firearm
discharge in last second). Fit on that same eligibility. Use bayview16
personal state, gear, motion, team activity, coarse anonymous step cues
and totals of excess activity across living listeners. Excess means at
least one local anonymous step with no friendly step in the same 125ms
bin. Current is the latest half second. Fresh requires no excess in the
preceding 1.5s. Team telemetry is assumed. No enemy coordinates, bearings,
number of enemies involved, emitter identity or future actions are inputs.

Actual adds personal assignment of excess activity. Wrong and lag use a
cyclic living teammate where possible, or same player a second ago.
Support adds potential teammate readiness, position, facing and movement.
Shared adds simultaneous excess activity with living teammates, shifted
rotates teammate timing by two bins within each half second. Both retain
the same counts. Simultaneous occupancy need not involve a common source.
In-range steps are replay estimates, not evidence of perception.

Open = strict first on own side to discharge a firearm within 1s, including
all live allies as competitors. Lead = same but at least 0.5s out. Fire
includes later shooters within 1s. First and exposed are strict directions
of the player's first opposing firearm damage exchange in 2s. Same tick
ties count as neither. Shared_hit means observer and a teammate damage
the same opponent with guns by 2s. Backed means observer takes gun damage
and an ally damages one of those attackers after their first hit on the
observer by 2s (comparison of first pairwise hit times only). Trade means
observer killed by enemy by 2s then different ally kills killer strictly
later within 1s of death. Clean is first outgoing plus no death at 2s.
Kill and death include any weapon up to 2s, kill requires opposing sides.
Early ends without event count as negatives. Direction fits separately
among strict exchanges only, a diagnostic, not a prospective alert.
All target IDs are used only to construct these labels.

Scores are ridge refits excluding both teams, tournament and map.
Series bootstrap intervals with predictions fixed are exploratory.
Gain positive favors model over ref. Brier and net_mse store reference
loss in other. Net_mse compares first minus exposed, and kill minus
death, using differences of probabilities against indicator differences.
Paired contrasts compare fresh to silent (no excess for 2s) in same
team-clock, averaging clocks equally. Alone restricts fresh to players
without same-bin excess at any living teammate. No causal claims.
Density adds own and teammate counts plus expected overlap at random.
Aligned and stale add simultaneous and shifted overlap to density.

Identity experiments require >=2 quiet teammates including observer.
Open retains the same criterion. Contact in these experiments now means
a unique player in the first opposing firearm damage affecting their
side by 2s, with strict direction. Competing nonquiet players, ties,
round end or no contact can leave no eligible winner. Predictors only
use observer and team information at the pause. Direct_* predicts
each quiet candidate as winner including no-winner clocks in training.
Clip to [0,1] and proportionally cap team sums at one. Other models
learn centered within-team ridge on training clocks with a winner.
Add back uniform prior, truncate negative weights and renormalize.
Top1 and choice_brier evaluate conditional player assignment among
clocks with a winner. Fresh and current require at least one such cue
among candidates, mixed additionally needs a candidate without one.

Prospective scores retain no-winner clocks. Multiply conditional
assignments by direct_total team probability. Rerank instead uses
direct_actual team probability with actual assignments and half averages
rerank and direct_actual. Joint is summed Brier over candidates and
no eligible winner. Top1 scores correct names with fractional tie credit.
Estimate is mean maximum probability. Lead also requires >=0.5s warning.
Events counts qualifying outcomes independent of name. Chance selects a
uniform candidate. First_* uses the first clock per side and round where
direct_total team probability reaches threshold. Personal_0.2 uses the
first maximum direct_actual player probability >=0.20. Compare the same
alerts for every model in each scope, omit groups below 30 clocks.
"""

import numpy as np
import pandas as pd
from bayview16 import fit, matrix
from history16 import OUT, development
from rotateroute16 import bootstrap
from tideview16 import covariates


def design(d, h):
    t, x, cols, _ = covariates(d, h)
    base, forms, bits, _, _ = matrix(d, h, t, x, cols)
    del x
    r, i = t["r"], t["i"]
    j = 5 * (i // 5)[:, None] + (i[:, None] + np.arange(1, 5)) % 5
    lookup = np.full((len(d), 10), -1)
    lookup[r, i] = np.arange(len(r))
    peer = lookup[r[:, None], j]
    live = peer >= 0
    pos = h[r, -1, i, :3]
    other = h[r[:, None], -1, j, :3]
    gap = other - pos[:, None, :]
    near = np.exp(-np.linalg.norm(gap, axis=2) / 650) * live
    yaw = np.deg2rad(h[r, -1, i, 3])
    other_yaw = np.deg2rad(h[r[:, None], -1, j, 3])
    aligned = (np.cos(yaw[:, None] - other_yaw) + 1) / 2
    ready = t["weapon"][peer] & ~t["blind"][peer] & live
    local = near * ready
    moved = t["runner"][peer] & live
    current = bits[:, :4].any(1)
    team = current[peer] & live
    support = np.c_[
        local.max(1),
        local.sum(1),
        (local * aligned).max(1),
        (moved * local).max(1),
        (team * near).max(1),
        (team * local).max(1),
        team.sum(1) * current,
        (team * local).max(1) * current,
        (team * aligned * local).max(1) * current,
        current * t["fresh"],
        t["fresh"] * t["weapon"],
    ]

    def block(shift):
        result = []
        for k in [0, 4]:
            y = bits[:, k : k + 4]
            b = np.roll(y[peer], shift, axis=2)
            joint = np.sum(y[:, None, :] & b, axis=2) * live
            e = joint > 0
            result.extend(
                [
                    e.sum(1),
                    joint.sum(1),
                    (e * near).max(1),
                    (e * local).max(1),
                    (e * local * aligned).max(1),
                    (e * local * moved).max(1),
                    e.any(1) * t["fresh"],
                ]
            )
        return np.column_stack(result)

    # Retain the number of occupied bins per teammate and observer.
    # Under a uniform bin permutation expected overlap is the product /4.
    counts = []
    for k in [0, 4]:
        count = bits[:, k : k + 4].sum(1)
        busy = count[peer] * live
        joint = busy * count[:, None] / 4
        e = joint > 0
        counts.extend(
            [
                count,
                busy.sum(1),
                busy.max(1),
                e.sum(1),
                joint.sum(1),
                (joint * near).max(1),
                (joint * local).max(1),
                (joint * local * aligned).max(1),
                (joint * local * moved).max(1),
                e.any(1) * t["fresh"],
            ]
        )
    blocks = [base, support, block(0), block(2), np.column_stack(counts)]
    ends = np.cumsum([a.shape[1] for a in blocks])
    a, b, c, dend, last = ends
    forms["support"] = np.r_[forms["actual"], a:b]
    forms["shared"] = np.r_[forms["support"], b:c]
    forms["shifted"] = np.r_[forms["support"], c:dend]
    forms["density"] = np.r_[forms["support"], dend:last]
    forms["aligned"] = np.r_[forms["density"], b:c]
    forms["stale"] = np.r_[forms["density"], c:dend]
    t["silent"] = ~bits.any(1)
    t["shared"] = ((bits[:, :4][:, None, :] & bits[peer, :4]).any(2) & live).any(1)
    return t, np.column_stack(blocks), forms


def targets(t):
    r, i = t["r"], t["i"]
    s = np.arange(10)
    ally = (s // 5 == i[:, None] // 5) & (s != i[:, None])
    fire = np.load(OUT / "nextfire-local.npy")
    fire = np.where(fire > 0, fire, 999)
    shot = fire[r, i]
    first = (shot <= 64) & (shot < np.where(ally, fire[r], 999).min(1))
    hit = np.load(OUT / "gunlabels-local.npy")[..., 0]
    hit = np.where((hit > 0) & (hit <= 128), hit, 999)
    out = hit[r, i]
    inc = hit[r, :, i]
    ahead = out.min(1) < inc.min(1)
    behind = inc.min(1) < out.min(1)
    helping = hit[r]
    common = ((out[:, None, :] < 999) & (helping < 999) & ally[:, :, None]).any((1, 2))
    supported = ((inc[:, None, :] < helping) & (helping < 999) & ally[:, :, None]).any((1, 2))
    info = np.load(OUT / "outcomes-local.npz")
    when = info["when"]
    who = info["who"]
    delay = when[r, i]
    lost = (delay > 0) & (delay <= 128)
    killer = who[r, i]
    reply = when[r, killer] - delay
    back = who[r, killer]
    trade = (
        lost
        & (killer >= 0)
        & (killer // 5 != i // 5)
        & (reply > 0)
        & (reply <= 64)
        & (back // 5 == i // 5)
        & (back != i)
    )
    kill = ((when[r] > 0) & (when[r] <= 128) & (who[r] == i[:, None]) & (s // 5 != i[:, None] // 5)).any(1)
    return dict(
        open=first,
        lead=first & (shot >= 32),
        fire=shot <= 64,
        first=ahead,
        exposed=behind,
        contact=ahead | behind,
        clean=ahead & ~lost,
        shared_hit=common,
        backed=supported,
        kill=kill,
        death=lost,
        trade=trade,
    )


def contrast(d, t, ys, rows):
    r, i = t["r"], t["i"]
    side = 2 * r + i // 5
    for scope, m in dict(
        all=r >= 0, ready=t["weapon"] & ~t["blind"], anonymous=t["anonymous"], alone=~t["shared"]
    ).items():
        one = t["fresh"] & m
        two = t["silent"] & (m if scope != "alone" else True)
        na = np.bincount(side[one], minlength=2 * len(d))
        nb = np.bincount(side[two], minlength=2 * len(d))
        chosen = np.flatnonzero((na > 0) & (nb > 0))
        if len(chosen) < 40:
            continue
        test = bootstrap(d, chosen // 2)
        for key, value in ys.items():
            a = np.bincount(side[one], value[one], minlength=len(na))[chosen] / na[chosen]
            b = np.bincount(side[two], value[two], minlength=len(nb))[chosen] / nb[chosen]
            rows.append(
                dict(score="paired", scope=scope, task=key, n=len(chosen), rate=a.mean(), other=b.mean(), **test(a - b))
            )


def identities(d, r, x, forms, y, sample):
    """Train on clocks with a winner. Predict for every eligible clock."""
    from exactbridge16 import partners

    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    chunks = [np.flatnonzero((g == j) & sample) for j in range(len(ix))]
    gram = np.stack([x[k].T @ x[k] for k in chunks])
    rhs = np.stack([x[k].T @ y[k] for k in chunks])
    filled = np.zeros(len(r), int)
    pred = {key: np.zeros(len(r)) for key in forms}
    for tr, te in partners(d, r[ix], 0, "both", True):
        take = np.flatnonzero(te[g])
        filled[take] += 1
        a = gram[tr].sum(0)
        b = rhs[tr].sum(0)
        for key, cols in forms.items():
            beta = np.linalg.solve(a[np.ix_(cols, cols)] + 20 * np.eye(len(cols)), b[cols])
            pred[key][take] = x[np.ix_(take, cols)] @ beta
    assert (filled == 1).all()
    return pred


def choice(d, t, x, forms, ys, rows):
    """Centered within-team ranking. Clock-level means use all eligible players."""
    r, i = t["r"], t["i"]
    group = 2 * r + i // 5
    size = 2 * len(d)
    hit = np.load(OUT / "gunlabels-local.npy")[..., 0]
    hit = np.where((hit > 0) & (hit <= 128), hit, 999)
    age = np.minimum(hit.min(2), hit.min(1))
    side = age.reshape(-1, 5)
    delay = age[r, i]
    earliest = (
        (delay < 999) & (delay == side[group].min(1)) & ((side[group] == delay[:, None]).sum(1) == 1) & ys["contact"]
    )
    shot = np.load(OUT / "nextfire-local.npy")[r, i]
    ng = np.bincount(group, minlength=size)
    fresh = np.bincount(group, t["fresh"], minlength=size)
    current = np.bincount(group, t["step_now"], minlength=size)
    variants = {k: forms[k] for k in ("total", "actual", "wrong", "lag", "shared", "support", "shifted")}
    ix = np.flatnonzero(ng[group] >= 2)
    unit = group[ix]
    groups, begin, code = np.unique(unit, return_index=True, return_inverse=True)
    assert (np.diff(unit) >= 0).all()
    n = ng[groups]
    centered = x[ix].copy()
    centered -= (np.add.reduceat(centered, begin, axis=0) / n[:, None])[code]
    direct = fit(
        d,
        r[ix],
        x[ix],
        np.c_[ys["open"][ix], earliest[ix]],
        {**variants, **{k: forms[k] for k in ("aligned", "density", "stale")}},
    )
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[groups // 2] * 2 + groups % 2
    order = np.argsort(d.seconds.to_numpy()[groups // 2], kind="stable")
    for col, (label, y) in enumerate(dict(open=ys["open"], contact=earliest).items()):
        win = y[ix]
        available = np.bincount(code, win)
        assert available.max() == 1
        active = available > 0
        lead = (shot if label == "open" else delay)[ix]
        pred = identities(d, r[ix], centered, variants, win - 1 / n[code], active[code])
        # Hold total hazard fixed for timing and all ranker comparisons.
        prob = np.bincount(code, direct["total"][:, col]).clip(0, 1)
        scores = {}
        probabilities = {}
        for key, val in pred.items():
            p = (1 / n[code] + val).clip(min=0)
            mass = np.bincount(code, p)[code]
            assert (mass > 0).all()
            p = p / mass
            probabilities[key] = p * prob[code]
            best = p == np.maximum.reduceat(p, begin)[code]
            credit = best / np.bincount(code, best)[code]
            scores[key] = dict(
                top1=np.bincount(code, credit * win),
                choice_brier=np.bincount(code, (p - win) ** 2),
                lead=np.bincount(code, credit * win * (lead >= 32)),
                estimate=np.maximum.reduceat(p, begin),
                joint=np.bincount(code, (prob[code] * p - win) ** 2) + (prob - active) ** 2,
            )
            if key == "actual":
                identities_p = p
        for key, raw in direct.items():
            val = raw[:, col]
            mass = np.bincount(code, val)
            probabilities["direct_" + key] = val / np.maximum(1, mass[code])
        base = probabilities["direct_actual"]
        probabilities["rerank"] = identities_p * np.bincount(code, base)[code]
        probabilities["half"] = (probabilities["rerank"] + base) * 0.5
        for key, p in probabilities.items():
            if key in scores:
                continue
            mass = np.bincount(code, p)
            assert mass.max() <= 1.00001
            best = p == np.maximum.reduceat(p, begin)[code]
            credit = best / np.bincount(code, best)[code]
            scores[key] = dict(
                top1=np.bincount(code, credit * win),
                lead=np.bincount(code, credit * win * (lead >= 32)),
                estimate=np.maximum.reduceat(p, begin),
                joint=np.bincount(code, (p - win) ** 2) + (mass - active) ** 2,
            )
        variants_test = [
            ("actual", "total"),
            ("actual", "lag"),
            ("actual", "wrong"),
            ("shared", "support"),
            ("shared", "shifted"),
        ]
        for name, m in dict(
            all=active,
            fresh=active & (fresh[groups] > 0),
            current=active & (current[groups] > 0),
            mixed=active & (current[groups] > 0) & (current[groups] < n),
        ).items():
            compare = bootstrap(d, groups[m] // 2)
            for a, b in variants_test:
                for metric in ("top1", "choice_brier"):
                    left = scores[a][metric][m]
                    right = scores[b][metric][m]
                    delta = left - right if metric == "top1" else right - left
                    rows.append(
                        dict(
                            score=metric,
                            scope=name,
                            task=label,
                            model=a,
                            ref=b,
                            n=len(left),
                            rate=left.mean(),
                            other=right.mean(),
                            estimate=scores[a]["estimate"][m].mean() if metric == "top1" else np.nan,
                            chance=(1 / n[m]).mean(),
                            **compare(delta),
                        )
                    )
        triggers = {"all": np.arange(len(groups))}
        for thresh in (0.15, 0.25, 0.4):
            take = order[prob[order] >= thresh]
            triggers[f"first_{thresh}"] = take[np.unique(seq[take], return_index=True)[1]]
        take = order[scores["direct_actual"]["estimate"][order] >= 0.2]
        triggers["personal_0.2"] = take[np.unique(seq[take], return_index=True)[1]]
        for name, m in triggers.items():
            if len(m) < 30:
                continue
            compare = bootstrap(d, groups[m] // 2)
            for a, b in variants_test + [
                ("actual", "direct_actual"),
                ("actual", "direct_total"),
                ("direct_actual", "direct_total"),
                ("direct_actual", "direct_wrong"),
                ("direct_actual", "direct_lag"),
                ("direct_shared", "direct_support"),
                ("direct_shared", "direct_shifted"),
                ("direct_aligned", "direct_density"),
                ("direct_aligned", "direct_stale"),
                ("rerank", "direct_actual"),
                ("half", "direct_actual"),
            ]:
                if name != "all" and (a, b) not in [
                    ("actual", "total"),
                    ("direct_actual", "direct_total"),
                    ("half", "direct_actual"),
                ]:
                    continue
                for metric in ("top1", "lead", "joint"):
                    left = scores[a][metric][m]
                    right = scores[b][metric][m]
                    delta = right - left if metric == "joint" else left - right
                    estimate = scores[a]["estimate"][m]
                    if a in pred:
                        estimate = estimate * prob[m]
                    rows.append(
                        dict(
                            score="prospective_" + metric,
                            scope=name,
                            task=label,
                            model=a,
                            ref=b,
                            n=len(m),
                            events=active[m].sum(),
                            rate=left.mean(),
                            other=right.mean(),
                            estimate=estimate.mean() if metric == "top1" else np.nan,
                            chance=(active[m] / n[m]).mean(),
                            **compare(delta),
                        )
                    )


def signed(d, t, ys, p, rows):
    r = t["r"]
    for plus, minus in [("first", "exposed"), ("kill", "death")]:
        y = ys[plus].astype(float) - ys[minus]
        a = list(ys).index(plus)
        b = list(ys).index(minus)
        for name, m in dict(quiet=r >= 0, current=t["step_now"], fresh=t["fresh"]).items():
            compare = bootstrap(d, r[m])
            for model, ref in [("actual", "total"), ("actual", "wrong"), ("actual", "lag"), ("shared", "support")]:
                left = p[model][m, a] - p[model][m, b]
                right = p[ref][m, a] - p[ref][m, b]
                real = (y[m] - left) ** 2
                control = (y[m] - right) ** 2
                rows.append(
                    dict(
                        score="net_mse",
                        task=plus,
                        scope=name,
                        n=m.sum(),
                        rate=y[m].mean(),
                        model=model,
                        ref=ref,
                        estimate=left.mean(),
                        other=control.mean(),
                        brier=real.mean(),
                        **compare(control - real),
                    )
                )


def main():
    d, h = development()[:2]
    t, x, forms = design(d, h)
    q = t["quiet"]
    t = {k: v[q] for k, v in t.items() if v.shape == q.shape}
    r = t["r"]
    x = x[q]
    ys = targets(t)
    rows = []
    contrast(d, t, ys, rows)
    p = fit(d, r, x, np.column_stack(list(ys.values())), forms)
    signed(d, t, ys, p, rows)
    choice(d, t, x, forms, ys, rows)
    for condition in (False, True):
        use = ys["contact"] if condition else r >= 0
        task = {"direction": ys["first"][use]} if condition else ys
        est = fit(d, r[use], x[use], task["direction"][:, None], forms) if condition else p
        for name, m in dict(quiet=r >= 0, fresh=t["fresh"], current=t["step_now"]).items():
            mask = m[use]
            interval = bootstrap(d, r[use][mask])
            for k, (key, y) in enumerate(task.items()):
                for model, ref in [
                    ("actual", "total"),
                    ("actual", "wrong"),
                    ("actual", "lag"),
                    ("shared", "actual"),
                    ("shared", "support"),
                    ("shared", "shifted"),
                    ("aligned", "density"),
                    ("aligned", "stale"),
                ]:
                    if name != "quiet" and key not in ("open", "first", "exposed", "direction", "shared_hit", "backed"):
                        continue
                    if name != "quiet" and ref not in ("total", "shifted"):
                        continue
                    z = y[mask]
                    a = est[model][mask, k]
                    b = est[ref][mask, k]
                    loss = (a - z) ** 2
                    base = (b - z) ** 2
                    rows.append(
                        dict(
                            score="brier",
                            scope=name,
                            task=key,
                            model=model,
                            ref=ref,
                            n=len(z),
                            events=z.sum(),
                            rate=z.mean(),
                            estimate=a.mean(),
                            other=base.mean(),
                            brier=loss.mean(),
                            **interval(base - loss),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "coveview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
