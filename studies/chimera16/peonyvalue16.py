"""Peony. Can third-party exchanges predict a lasting numerical lead?

Primary before scoring is T-win Brier on the first eligible opposing gun
kill per development round in the strict transfer refit, versus Orchid
Chain. Fit using all permitted active kill clocks. Forecast the change
in killer-side numerical margin through eight seconds, carrying the final
roster forward for short rounds. Use the predicted movement in this margin
from three-second Orchid Flow engagements, relative to what the same direct
model could anticipate without them. Estimate the local relationship of
margin change to round win using training rows only. As in Orchid, transfer
half the resulting correction to Magnolia Challenge.

Take each surviving player's unique first opposing firearm HP exchange
through +192 ticks, then their outcome by that deadline. Distinguish
personal kill and survival, personal kill then death, death to the same
opponent, other death, surviving while a teammate kills the opponent,
and other survival. Tied first directed pairs and no engagement
contribute zero to all six totals. Split participants into current killer,
other allies, opponents meeting the killer, and other opponents. This is
retrospective replay supervision. No requirement that players could see
or hear each other. Multiple actors can belong to one engagement.

Only outer-training rows supply observed outcomes to fits. Held forecasts
are expectations of additive summaries, with no independence assumption.
No observed future or duration enters prediction. Follow measures the
extra margin change after +192 through +512. Terminal rosters remain
fixed after each round. Equal clock weights, first by tick then row.
Intervals resample series with fixed predictions. Refits overlap.
Margin MSE in players squared clips the held estimates to [-5,5].
Matched is the direct probability, Added adds the full unshrunk Bridge
movement to it. Quick uses the three-second change. Gear weights losses by
0.5 to 1.0 according to equipment at the pause. Bypass uses the win residual
directly. Personal isolates the killer and players meeting the killer. Teams
pools outcomes by side only and Wrong changes the focal role at inference.
Direct and Apart replace the Flow law only.

Exploratory beyond the primary. The incumbent already includes an Iris
two-second loss distribution. Conditional controls add the two observed
loss counts to the training projection and use the corresponding held
Iris expectations, excluding their contribution from new win adjustments.
Flow_extra and Chain_extra use these residuals. Flow_margin and Chain_margin
also route these increments through the eight-second change. Chain role
totals use Nectar's first damage dealt, instead of first exchange in either
direction. Flow_extra is evaluated against the same eight-second roster
baseline plus two-second predictions. Count is the two-second prediction
control. All corrections use training outcomes only.

After scoring the primary, ask whether a 5v4 persists as any numerical
lead eight seconds later. Train on active clocks with exactly one player
advantage. Score first eligible 5v4 only. Both integrates Flow and Cross
as additive corrections to the direct retention forecast. Personal uses
the current killer and opponents who next exchange HP with that killer.
Loss alerts select predicted retention at most 40% or 50%, a hit means
the lead is erased or reversed. Win and priced report the opening side's
round result and Chain odds within each alert group. These exploratory
diagnostics do not use the actual eight-second result for selection.

Additional controls after seeing overconfidence in high-risk alerts.
Shrink mixes 25 percent of the training-fold 5v4 retention rate into
Both. Apply prices the predicted retention change vs Count, using half
of the training 5v4 winner-rate difference between retained and lost
leads. These marginal rates describe groups with different gear and
positions. They cannot establish a causal value for preserving the lead.
Reports score retention through the boundary, with no test-time filters
on unresolved rounds or future damage.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import (
    OUT,
    cross,
    design,
    evaluate,
    first,
    fit,
    groups,
    intercept,
    load,
    observed,
    predictors,
    read,
    relative,
    rotate,
)
from orchidvalue16 import panel as reference
from scipy.special import expit


def truth(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["r"])
    hp = np.full((n, 10, 10), 193)
    gun = np.full_like(hp, 193)
    lost = np.full((n, 10), 513)
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for k in np.flatnonzero(z["active"]):
        _, tick, i, j, w, kind, damage = ev[lo[k] : hi[k]].T
        age = tick - z["tick"][k]
        use = (age > 0) & (age <= 512) & (j >= 0)
        deaths = use & (kind == 1)
        np.minimum.at(lost[k], j[deaths], age[deaths])
        pair = use & (i >= 0) & (i // 5 != j // 5) & (w > 0) & (age <= 192)
        for out, flag in [(hp, (kind == 0) & (damage > 0)), (gun, kind == 1)]:
            ok = pair & flag
            np.minimum.at(out[k], (i[ok], j[ok]), age[ok])
    same = np.concatenate([hp, hp.transpose(0, 2, 1)], 2)
    t = same.min(2)
    unique = (same == t[:, :, None]).sum(2) == 1
    who = same.argmin(2) % 10
    row = np.arange(n)[:, None]
    slot = np.arange(10)
    alive = z["x"][:, 1, :, 5] > 0
    assert not (unique & (~alive | ~alive[row, who])).any()
    assert not ((lost <= 512) & ~alive).any()
    own = gun[row, slot, who] <= 192
    reverse = gun[row, who, slot] <= 192
    team = gun.reshape(n, 2, 5, 10).min(2)[row, slot // 5, who] <= 192
    dead = lost <= 192
    status = np.select([own & ~dead, own, reverse, dead, team], [0, 1, 2, 3, 4], default=5)
    a, b = np.where(unique)
    outcome = np.zeros((n, 10, 5, 6))
    outcome[a, b, who[a, b] % 5, status[a, b]] = 1

    def margin(when, weights=1):
        count = relative((lost <= when) * weights, z["i"])
        return count[:, 0] - count[:, 1]

    stock = z["x"][:, 1, :, 7]
    gear = 0.5 + 0.5 * (stock / 5000).clip(0, 1)
    early = margin(192)
    long = margin(512)
    assert (long[z["active"]] <= z["right"][z["active"]]).all()
    print(
        "engagements",
        outcome.sum((0, 1, 2)),
        "8s margin changes",
        np.unique(long[z["active"]], return_counts=True),
        flush=True,
    )
    return groups(outcome, z["i"]), dict(bridge=long, quick=early, follow=long - early, gear=margin(512, gear))


def source(z, s, ix, key):
    with np.load(OUT / f"orchidnet-{s}-{key}-local.npz") as f:
        np.testing.assert_array_equal(f["idx"], ix)
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        q = f["pred"][:, :-1].reshape(-1, 10, 181)
    np.testing.assert_allclose(q.sum(2), z["x"][ix, 1, :, 5] > 0, atol=3e-6)
    return q[:, :, :180].reshape(len(ix), 10, 5, 6, 6).sum(3, dtype=float)


def split(a):
    team = a.reshape(len(a), 2, 2, 6).sum(2)
    return dict(full=a, teams=team, contact=team.sum(2), loss=team[:, :, 1:4].sum(2), personal=a[:, [0, 2]])


def panel(z, control, actual, margin, ix, old, s, loss, obs):
    r = z["r"]
    with np.load(OUT / "islegrid-local.npz") as f:
        j = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][j])
        tr, te = f[s + "_train"][:, j], f[s + "_test"][:, j]
    sign = z["sign"]
    y = z["frame"].win.to_numpy(float)
    won = np.where(sign > 0, y, 1 - y)
    item = source(z, s, ix, "flow")
    role = z["i"][ix]
    peer = rotate(z["x"][ix, 1, :, 5] > 0)[np.arange(len(ix)), role]
    pred = split(groups(item, role))
    pred["wrong"] = groups(item, peer)
    for key in ["apart", "direct"]:
        pred[key] = groups(source(z, s, ix, key), role)
    real = split(actual)
    extra = cross(z, s, ix)
    pred_q = groups(load(z, s, "chain", ix), role)
    real_q = groups(obs, z["i"])
    marked = np.zeros(len(ix))
    changes = {}
    deltas = {}

    def put(bank, name, keep, value):
        bank.setdefault(name, np.zeros(len(ix)))[keep] = value

    for train, test in zip(tr, te, strict=True):
        keep = test[ix]
        if not keep.any():
            continue
        marked[keep] += 1
        u = train & z["active"]
        v = ix[keep]
        assert not np.intersect1d(r[u], r[v]).size
        m = intercept(design(control, u))
        a = m[u]
        b = m[v]
        beta = fit(a, won[u], 180)
        p = expit(a @ beta)
        q = expit(b @ beta)
        np.testing.assert_allclose(np.where(sign[v] > 0, q, 1 - q), old["matched"][keep])
        weight = p * (1 - p)
        eye = np.eye(a.shape[1]) * 180
        eye[0, 0] = 0
        lhs = (a.T * weight) @ a + eye
        operator = np.linalg.solve(lhs, a.T * weight)
        targets = np.column_stack([k[u] for k in margin.values()])
        theta = operator @ targets
        residual = targets - a @ theta
        slope = (residual.T @ (won[u] - p)) / ((residual**2).T @ weight + 8)
        # Project out the expected number of losses already in Iris.
        scale = loss[u].std(0).clip(0.08)
        a2 = np.c_[a, loss[u] / scale]
        b2 = np.c_[b, extra[keep] / scale]
        eye2 = np.eye(a2.shape[1]) * 180
        eye2[0, 0] = 0
        operator2 = np.linalg.solve((a2.T * weight) @ a2 + eye2, a2.T * weight)
        future = margin["bridge"][u]
        center = operator2 @ future
        resid = future - a2 @ center
        scale_y = resid @ (won[u] - p) / ((resid**2) @ weight + 8)
        put(deltas, "count", keep, b2 @ center)
        for name, fdata, estimated in [("flow", actual, pred["full"]), ("chain", real_q, pred_q)]:
            data = fdata[u].reshape(len(a2), -1)
            spread = data.std(0).clip(0.08)
            data = data / spread
            zeta = operator2 @ data
            excess = data - a2 @ zeta
            held = estimated[keep].reshape(len(v), -1) / spread - b2 @ zeta
            response = np.c_[won[u] - p, resid * weight]
            coef = np.linalg.solve((excess.T * weight) @ excess + 100 * np.eye(excess.shape[1]), excess.T @ response)
            price, players = (held @ coef).T
            put(deltas, name + "_extra", keep, b2 @ center + players)
            put(changes, name + "_extra", keep, q * (1 - q) * price)
            put(changes, name + "_margin", keep, q * (1 - q) * players * scale_y)
        for key, events in real.items():
            f = events[u].reshape(len(a), -1)
            scale = f.std(0).clip(0.08)
            f = f / scale
            proj = operator @ f
            h = f - a @ proj
            ridge = h.T @ (weight[:, None] * h) + np.eye(f.shape[1]) * 100
            coef = np.linalg.solve(ridge, h.T @ (weight[:, None] * residual))
            end = np.linalg.solve(ridge, h.T @ (won[u] - p))
            for model in ["full", "direct", "apart", "wrong"] if key == "full" else [key]:
                est = pred[model][keep].reshape(len(v), -1) / scale
                excess = est - b @ proj
                adj = excess @ coef
                base = b @ theta
                adjwin = (q * (1 - q))[:, None] * (adj * slope)
                if model == "full":
                    for j, name in enumerate(margin):
                        put(changes, name, keep, adjwin[:, j])
                        put(deltas, name + "_base", keep, base[:, j])
                        put(deltas, name, keep, base[:, j] + adj[:, j])
                    put(changes, "bypass", keep, q * (1 - q) * (excess @ end))
                else:
                    put(changes, model, keep, adjwin[:, 0])
                    put(deltas, model, keep, base[:, 0] + adj[:, 0])
    np.testing.assert_array_equal(marked, 1)
    bank = {k: (old["challenge"] + 0.5 * sign[ix] * d).clip(0.001, 0.999) for k, d in changes.items()}
    bank.update(
        chain=old["chain"],
        challenge=old["challenge"],
        matched=old["matched"],
        added=(old["matched"] + sign[ix] * changes["bridge"]).clip(0.001, 0.999),
    )
    return bank, deltas


def advantage(z, t, raw, s, ix, loss, margin):
    # Estimate probabilities conditional on a current lead of exactly one.
    # Score once per round at the first 5v4. Irrespective of match result.
    r = z["r"]
    with np.load(OUT / "islegrid-local.npz") as f:
        j = np.searchsorted(f["r"], r)
        tr, te = f[s + "_train"][:, j], f[s + "_test"][:, j]
    flow = source(z, s, ix, "flow")
    actor = z["i"][ix]
    dealer = groups(flow, actor)
    base = cross(z, s, ix)
    lead = z["left"] - z["right"] == 1
    y = (margin["bridge"] >= 0).astype(float)
    template = dict(
        count=loss,
        personal=t[:, [0, 2]].reshape(len(t), -1),
        flow=t.reshape(len(t), -1),
        team=t.reshape(len(t), 2, 2, 6).sum(2).reshape(len(t), -1),
    )
    forecast = dict(
        count=base,
        personal=dealer[:, [0, 2]].reshape(len(ix), -1),
        flow=dealer.reshape(len(ix), -1),
        team=dealer.reshape(len(ix), 2, 2, 6).sum(2).reshape(len(ix), -1),
    )
    template["both"] = np.c_[loss, template["flow"]]
    forecast["both"] = np.c_[base, forecast["flow"]]
    out = {k: np.full(len(ix), np.nan) for k in [*template, "direct", "shrink", "effect"]}
    for train, test in zip(tr, te, strict=True):
        keep = test[ix] & lead[ix]
        if not keep.any():
            continue
        u = train & z["active"] & lead
        v = ix[keep]
        m = intercept(design(raw, u))
        a = m[u]
        b = m[v]
        beta = fit(a, y[u], 100)
        p = expit(a @ beta)
        q = expit(b @ beta)
        out["direct"][keep] = q
        weight = p * (1 - p)
        penalty = 100 * np.eye(a.shape[1])
        penalty[0, 0] = 0
        operator = np.linalg.solve((a.T * weight) @ a + penalty, a.T * weight)
        for name, events in template.items():
            f = events[u]
            scale = f.std(0).clip(0.08)
            f = f / scale
            proj = operator @ f
            excess = f - a @ proj
            values = forecast[name][keep] / scale - b @ proj
            effect = np.linalg.solve((excess.T * weight) @ excess + np.eye(f.shape[1]) * 60, excess.T @ (y[u] - p))
            out[name][keep] = (q + q * (1 - q) * (values @ effect)).clip(0.001, 0.999)
        opening = u & (z["left"] == 5) & (z["right"] == 4)
        won = z["frame"].win.to_numpy(float)
        own = np.where(z["sign"] > 0, won, 1 - won)
        out["shrink"][keep] = 0.75 * out["both"][keep] + 0.25 * y[opening].mean()
        out["effect"][keep] = own[opening & (y == 1)].mean() - own[opening & (y == 0)].mean()
    return out, y


def reports(z, rows, s, ix, g, keep, target, bank):
    assert np.isfinite(np.stack([p[g] for p in keep.values()])).all()
    frame = z["frame"].iloc[ix[g]].reset_index(drop=True)
    tests = [
        ("direct", "both"),
        ("count", "both"),
        ("flow", "both"),
        ("direct", "flow"),
        ("personal", "flow"),
        ("team", "flow"),
        ("both", "shrink"),
        ("direct", "shrink"),
    ]
    evaluate(
        rows,
        s,
        "kill",
        "opening",
        frame,
        target[ix[g]],
        {k: p[g] for k, p in keep.items()},
        tests,
        np.ones(len(g)),
        task="retain",
    )
    shift = keep["effect"][g] * (keep["both"][g] - keep["count"][g])
    win = bank["chain"][g]
    apply = (win + 0.5 * z["sign"][ix[g]] * shift).clip(0.001, 0.999)
    evaluate(
        rows,
        s,
        "kill",
        "opening",
        frame,
        frame.win.to_numpy(float),
        dict(chain=win, apply=apply),
        [("chain", "apply")],
        np.ones(len(g)),
        task="retain_win",
    )
    for model in ["direct", "count", "both", "shrink"]:
        a = keep[model]
        for threshold in [0.4, 0.5]:
            b = g[a[g] <= threshold]
            if not len(b):
                continue
            j = ix[b]
            y = z["frame"].win.to_numpy(float)[j]
            won = np.where(z["sign"][j] > 0, y, 1 - y)
            rows.append(
                dict(
                    split=s,
                    policy="kill",
                    task="loss_alert",
                    scope=f"at{threshold:.1f}",
                    model=model,
                    n=len(b),
                    rounds=len(g),
                    mean=1 - a[b].mean(),
                    obs=1 - target[j].mean(),
                    hits=int((1 - target[j]).sum()),
                    false=int(target[j].sum()),
                    win=won.mean(),
                    priced=np.where(z["sign"][j] > 0, bank["chain"][b], 1 - bank["chain"][b]).mean(),
                )
            )
    if s == "strict":
        q = keep["both"]
        for flag in (0, 1):
            a = g[target[ix[g]] == flag]
            b = a[np.argmax(keep["direct"][a] - q[a])]
            j = ix[b]
            print(
                "retention",
                z["kills"][j],
                z["frame"]["map"].iat[j],
                z["frame"]["round"].iat[j],
                z["frame"].win.iat[j],
                target[j],
                keep["direct"][b],
                q[b],
                bank["chain"][b],
            )


def main():
    z = read()
    raw, control = predictors(z)
    obs, loss, shot = observed(z)
    actual, margin = truth(z)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, old, _ = reference(z, obs, loss, shot, raw, control, s)
        bank, delta = panel(z, control, actual, margin, ix, old, s, loss, obs)
        head = first(z["r"][ix], z["tick"][ix], -ix)
        scopes = dict(first=head, all=np.arange(len(ix)), later=np.setdiff1d(np.arange(len(ix)), head))
        opening = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        keep, target = advantage(z, actual, control, s, ix, loss, margin)
        reports(z, rows, s, ix, opening, keep, target, bank)
        if s == "strict":
            scopes["opening"] = opening
        for key, g in scopes.items():
            frame = z["frame"].iloc[ix[g]].reset_index(drop=True)
            tests = [
                ("chain", "bridge"),
                ("challenge", "bridge"),
                ("matched", "added"),
                ("bypass", "bridge"),
                ("quick", "bridge"),
                ("personal", "bridge"),
            ]
            if key in ("all", "first"):
                tests.extend([(k, "bridge") for k in ("contact", "teams", "loss", "direct", "apart", "wrong", "gear")])
                tests.extend([("chain", k) for k in ("gear", "bypass", "follow", "quick")])
            tests.extend([("chain", k) for k in ["flow_extra", "chain_extra", "flow_margin", "chain_margin"]])
            start = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                key,
                frame,
                frame.win.to_numpy(float),
                {k: p[g] for k, p in bank.items()},
                tests,
                np.ones(len(g)),
            )
            for task in ("bridge", "quick", "follow"):
                m = len(rows)
                compare = [(task + "_base", task)]
                if task == "bridge":
                    compare.extend([(k, task) for k in ["personal", "teams", "loss", "wrong"]])
                    compare.extend(
                        [
                            ("bridge_base", "count"),
                            ("count", "flow_extra"),
                            ("count", "chain_extra"),
                            ("flow_extra", "chain_extra"),
                        ]
                    )
                evaluate(
                    rows,
                    s,
                    "kill",
                    key,
                    frame,
                    0.5 + margin[task][ix[g]] / 10,
                    {k: 0.5 + a[g].clip(-5, 5) / 10 for k, a in delta.items()},
                    compare,
                    np.ones(len(g)),
                    task=task + "_mse",
                )
                for row in rows[m:]:
                    for field in ("base", "score", "gain", "low", "high", "drop3"):
                        row[field] *= 100
                    for field in ("obs", "mean", "base_mean"):
                        row[field] = 10 * (row[field] - 0.5)
                    row["base_ece"] = row["ece"] = np.nan
            row = rows[start]
            print(
                "result",
                s,
                key,
                len(g),
                *(round(row[k], 7) for k in ["base", "score", "gain", "low", "high"]),
                flush=True,
            )
        if s == "strict":
            np.testing.assert_allclose(
                np.mean((bank["chain"] - z["frame"].win.to_numpy(float)[ix]) ** 2), 0.1296124391, atol=1e-8
            )
            for b in head[np.argsort(-abs(bank["bridge"][head] - bank["chain"][head]))[:4]]:
                j = ix[b]
                print(
                    "case",
                    z["kills"][j],
                    z["frame"]["map"].iat[j],
                    z["frame"]["round"].iat[j],
                    z["frame"].win.iat[j],
                    bank["chain"][b],
                    bank["bridge"][b],
                    margin["quick"][j],
                    margin["bridge"][j],
                    delta["bridge_base"][b],
                    delta["bridge"][b],
                )
    pd.DataFrame(rows).to_csv(OUT / "peonyvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
