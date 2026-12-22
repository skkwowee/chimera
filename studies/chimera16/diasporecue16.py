"""Diaspore. Does an AWP holder have time to respond before the duel is lost?

Development spectator forecasts only. At each regular preplant clock assign
one non-AWP opponent to each living current AWP holder, ranked by existing
and projected firing geometry. No prior gun HP between them over the previous
second. Retain all no-contacts and trivial misses, including an opponent
who never shoots. Primary: rival shoots first then the holder kills them by
three seconds. Fire means a discharge anywhere, not necessarily at the other
player. Also distinguish the much rarer HP-first reversal. The weapon class
is frozen at the pause. No future shot, hit, held item, or kill is an input.

Compare body/weapon/line controls against scope, recent action, and a
timer proxy for recovery interacting with current and imminent openings.
Time placebo rolls the mechanism back half a second with geometry fixed.
Peer placebo uses live teammate readiness on the same frozen engagement.
Fits and inference use the same event pool for every variation.

An exploratory alternative predicts the chance of winning a reversal
as the probability of the designated kill times the conditional chance
of trailing given that kill. Estimate this latter law only from kills
in each outer training split. At evaluation every eligible holder gets
a forecast. Flat uses just that fold's conditional training frequency.
Compare against an identical chain without exact readiness.

After the aggregate checks, separate the trailing-shot endpoint from
leading-shot kills and diagnose which of scope, timers, or recent shots
is doing the work. Initiate requires the holder's first discharge to
precede the opponent's, allowing no opponent reply. No_timer removes
both primary and switch estimates while retaining scope × stopping.
No_recent removes own and rival recent fire and recoil, retaining
timers. All other controls remain in those ablations.

Strict refits remove the held teams, event and map. Teams removes the
teams and event. Maps holds one map out at a time. Each analysis uses
one vote per eligible holder per pause. Whole-series bootstrap intervals
hold fits fixed. These exploratory panels overlap. No causal interpretation
of the estimated readiness or tactical response.
"""

import numpy as np
import pandas as pd
from costhurt16 import family
from exactbridge16 import partners
from history16 import OUT, development
from irokocue16 import logistic
from monazitecue16 import observe
from reticleboard16 import clocks
from scipy.special import expit
from sugilitecue16 import forecast
from tidetail16 import intervals


def past(r, tick):
    data = np.load(OUT / "popfire-local.npz")["events"]
    data = data[
        (data[:, 4] == 1)
        & (data[:, 2] >= 0)
        & ((data[:, 5] == 2) | ((data[:, 5] == 0) & (data[:, 6] > 0) & (data[:, 3] >= 0)))
    ]
    lo, hi = np.searchsorted(data[:, 0], [r, r + 1])
    size = hi - lo
    row = np.repeat(np.arange(len(r)), size)
    ii = np.arange(len(row)) + (lo + size - size.cumsum())[row]
    dt = tick[row] - data[ii, 1]
    src, dst, _, kind = data[ii, 2:6].T
    hit = (kind == 0) & (dt >= 0) & (dt < 64)
    recent = np.zeros((len(r), 10, 10), bool)
    recent[row[hit], src[hit], dst[hit]] = True
    recent[row[hit], dst[hit], src[hit]] = True
    fire = []
    for lag in [0, 32]:
        shoot = (kind == 2) & (dt >= lag) & (dt < 128 + lag)
        since = np.full((len(r), 10), 128)
        np.minimum.at(since, (row[shoot], src[shoot]), dt[shoot] - lag)
        fire.append(since)
    return recent, fire


def samples():
    d = development()[0]
    with np.load(OUT / "costhurt-local.npz") as f:
        r = f["r"]
        w = family(f["held"])
        armor = f["armor"] > 0
        helmet = f["helmet"]

    def read(name, key):
        with np.load(OUT / (name + "-local.npz")) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[key]

    raw = read("reticleraw", "x")
    live = raw[:, -1, :, -1] > 0
    hand = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    s = read("edgeboard", "state")
    proj = read("triggerpath", "x")
    q = observe(r)
    recent, age = past(q["r"], q["tick"])

    # Sum of physical visibility, potential openings, both crosshairs and proximity.
    # An unexposed pair with no projected path must be within 900*log(5) units.
    row, i = np.where(live & (w == 1))
    other = (1 - i[:, None] // 5) * 5 + np.arange(5)
    ix = row[:, None]
    full = i[:, None] * 5 + other % 5
    pair = np.minimum(i[:, None], other) * 5 + np.maximum(i[:, None], other) - 5
    x = s[ix, full]
    route = proj[ix, pair]
    legal = live[ix, other] & (w[ix, other] != 1) & ~recent[ix, i[:, None], other]
    credible = (x[:, :, 0] >= 0.2) | (x[:, :, 9] > 0) | (x[:, :, 10] > 0) | (route[:, :, 2] > 0) | (route[:, :, 7] > 0)
    score = (
        x[:, :, 9]
        + x[:, :, 10]
        + route[:, :, 2]
        + route[:, :, 8]
        + x[:, :, 4]
        + x[:, :, 0]
        + 0.25 * (x[:, :, 2] + x[:, :, 3])
    )
    eligible = legal & credible
    a = np.where(eligible.any(1))[0]
    b = np.where(eligible, score, -1).argmax(1)[a]
    row, i, j = row[a], i[a], other[a, b]
    x = x[a, b]
    link = full[a, b]
    v = route[a, b]
    z = read("edgeboard-labels", "time")
    h1, h2 = z[row, link], z[row, j * 5 + i % 5]
    f1, f2 = q["shot"][row, i], q["shot"][row, j]
    k1, k2 = q["kill"][row, i, j], q["kill"][row, j, i]
    take = k1 <= 192
    opening = (f2 < f1) & (f2 <= 192)
    after = opening & take & (f1 <= k1)
    reverse = (h2 < h1) & take
    assert np.all(~take | (h1 <= k1))
    labels = dict(
        answer_kill=after,
        fire=f1 <= 64,
        kill=take,
        initiate=(f1 < f2) & (f1 <= k1) & take,
        answer=opening & (f1 <= f2 + 32) & (f1 <= 192),
        reverse=reverse,
        down=(k2 <= 192) & (k2 < f1),
    )
    n = len(i)
    fr = d.iloc[r[row]].reset_index(drop=True)
    _, ix, code = np.unique(
        d.groupby(["series", "demo"]).ngroup().to_numpy()[r[row]], return_index=True, return_inverse=True
    )
    demo = r[row[ix]]
    arena = fr["map"].to_numpy()[ix]
    folds = dict(
        strict=list(partners(d, demo, 0, "both", True)),
        teams=list(partners(d, demo, 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    plan = {s: tuple(np.stack(t)[:, code] for t in zip(*parts, strict=True)) for s, parts in folds.items()}
    for _, test in plan.values():
        assert (test.sum(0) == 1).all()

    near = x[:, 0]
    ready = hand[row, i]
    rival = hand[row, j]
    # Same pose and recent velocities in all models, including peer control.
    now = raw[:, -1]
    vel = np.linalg.norm(now[:, :, 14:16] - raw[:, 2, :, 14:16], axis=2) * 8
    # Use a neutral 125u/s on the single clock missing its 8-tick lag.
    vel = np.nan_to_num(vel, nan=125.0)
    stop = vel[row, i] < 40
    still = vel[row, j] < 40
    prior = raw[:, 0]
    aligned = x[:, 2] > 0.7
    line = np.maximum(x[:, 9], v[:, 2])
    held = np.maximum(x[:, 11], v[:, 8])
    comp = (s[:, :, 9] * s[:, :, 2]).reshape(len(r), 10, 5)
    base = np.column_stack(
        [
            x,
            v,
            vel[row, i] / 250,
            vel[row, j] / 250,
            stop,
            still,
            stop * near,
            comp[row, i].sum(1) - x[:, 11],
            comp[row, j].sum(1) - x[:, 12],
            armor[row, i],
            helmet[row, i],
            armor[row, j],
            helmet[row, j],
            ready[:, 1] / 5,
            rival[:, 1] / 30,
            ready[:, 2],
            rival[:, 2],
            *(w[row, j] == c for c in range(2, 9)),
        ]
    )

    def peer(idx):
        order = idx[:, None] // 5 * 5 + (idx[:, None] + np.arange(1, 6)) % 5
        return order[np.arange(n), live[row[:, None], order].argmax(1)]

    pi, pj = peer(i), peer(j)

    def fields(u, tick, p, b):
        remaining = np.nan_to_num(clocks(u), nan=0)
        timer = remaining[row, p]
        scope = np.nan_to_num(u[row, p, 10])
        cooldown = timer.clip(0, 64) / 64
        loaded = timer <= 2
        recoil = np.nan_to_num(u[row, p, 5]).clip(0, 12) / 12
        shot = np.exp(-age[tick][row, p] / 36)
        opp = np.exp(-age[tick][row, b] / 36)
        settled = scope * loaded * stop
        main = np.column_stack(
            [
                scope,
                cooldown,
                loaded,
                recoil,
                shot,
                opp,
                remaining[row, b].clip(0, 32) / 32,
                np.nan_to_num(u[row, b, 5]).clip(0, 12) / 12,
            ]
        )
        cross = np.column_stack(
            [
                settled,
                settled * held,
                settled * line,
                scope * near,
                scope * still,
                scope * aligned,
                cooldown * line,
                cooldown * held,
                shot * line,
                opp * held,
                opp * line,
            ]
        )
        return main, cross, scope, cooldown

    core, inter, scope, cool = fields(now, 0, i, j)
    old = fields(prior, 1, i, j)
    wrong = fields(now, 0, pi, pj)
    scoped_stop = scope * stop
    without_timer = np.c_[
        core[:, [0, 3, 4, 5, 7]], scoped_stop, scoped_stop * held, scoped_stop * line, inter[:, 3:6], inter[:, 8:]
    ]
    without_recent = np.c_[core[:, [0, 1, 2, 6]], inter[:, :8]]
    forms = dict(
        no_timer=without_timer,
        no_recent=without_recent,
        action=core,
        interaction=np.c_[core, inter],
        stale=np.c_[old[0], old[1]],
        peer=np.c_[wrong[0], wrong[1]],
        no_scope=np.c_[core[:, 1:], inter[:, 6:]],
        scope=core[:, :1],
    )
    meta = dict(
        group=q["r"][row],
        tick=q["tick"][row],
        r=r[row],
        i=i,
        j=j,
        scope=scope,
        cool=cool,
        stop=stop,
        line=line,
        f1=f1,
        f2=f2,
        h1=h1,
        h2=h2,
        k1=k1,
        k2=k2,
        past=age[0][row, i],
        rival=age[0][row, j],
        dist=-900 * np.log(near),
        quiet=q["history"][row] <= -64,
        fresh=(age[0][row, i] < 64),
        both=(pi != i) & (pj != j),
        lead=np.minimum(q["first"][row, i], q["first"][row, j]),
    )
    assert np.isfinite(base).all()
    assert np.all(np.isin(scope, [0, 1]))
    assert not np.any(labels["initiate"] & after)
    print(
        "candidate",
        n,
        fr.series.nunique(),
        "unique clocks",
        len(np.unique(row)),
        "active line",
        sum(line > 0),
        "scoped",
        sum(scope > 0),
        "timer",
        sum(cool > 0),
        "fired",
        sum(meta["fresh"]),
        {k: int(y.sum()) for k, y in labels.items()},
        flush=True,
    )
    return fr, base, forms, labels, meta, plan


def product(law, base, forms, labels, cv):
    # The information "who hit first" is never an input at evaluation.
    take = labels["kill"]
    for key in ["answer_kill", "reverse"]:
        y = labels[key]
        assert not (y & ~take).any()
        for model in ["raw", "interaction"]:
            x = base if model == "raw" else np.column_stack([base, forms[model]])
            q = law["kill"][model]
            flat = np.empty(len(take))
            branch = np.empty(len(take))
            for tr, te in zip(*cv, strict=True):
                use = tr & take
                avg, scale = x[use].mean(0), x[use].std(0).clip(min=0.025)

                def design(mask, x=x, avg=avg, scale=scale):
                    return np.c_[np.ones(mask.sum()), ((x[mask] - avg) / scale).clip(-5, 5)]

                beta = logistic(design(use), y[use], penalty=100)
                branch[te] = expit(design(te) @ beta)
                flat[te] = y[use].mean()
            law[key]["flat_" + model] = q * flat
            law[key]["branch_" + model] = q * branch
            assert np.all((branch > 0) & (branch < 1))


def evaluate(rows, split, fr, law, labels, m):
    line = m["line"] > 0
    allrows = np.ones(len(line), bool)
    for target, models in law.items():
        y = labels[target]
        scores = {k: (p - y) ** 2 for k, p in models.items()}
        links = [("raw", model) for model in models if model != "raw"]
        links += [
            (model, "interaction")
            for model in ["action", "stale", "peer", "no_scope", "no_timer", "no_recent", "scope"]
        ]
        if "branch_interaction" in scores:
            links += [
                ("flat_interaction", "branch_interaction"),
                ("branch_raw", "branch_interaction"),
                ("interaction", "branch_interaction"),
                ("raw", "flat_interaction"),
            ]
        scopes = {"all": allrows}
        if split == "strict" and target in {"fire", "kill", "initiate", "answer_kill", "reverse"}:
            scopes.update(line=line, hidden=~line, quiet=m["quiet"], two_peers=m["both"])
        for segment, mask in scopes.items():
            pairs = (
                list(dict.fromkeys(links))
                if segment == "all"
                else [("raw", "interaction"), ("stale", "interaction"), ("peer", "interaction")]
            )
            n = mask.sum()
            dif = np.column_stack([scores[a][mask] - scores[b][mask] for a, b in pairs])
            ci = intervals(fr.iloc[mask], np.ones(n) / n, dif)
            for i, (a, b) in enumerate(pairs):
                rec = dict(
                    split=split,
                    target=target,
                    scope=segment,
                    reference=a,
                    model=b,
                    n=n,
                    positives=y[mask].sum(),
                    expected=models[b][mask].sum(),
                    ref_brier=scores[a][mask].mean(),
                    brier=scores[b][mask].mean(),
                    gain=dif[:, i].mean(),
                    **{name: v[i] for name, v in ci.items()},
                )
                rows.append(rec)
                if segment == "all" and (
                    (a == "raw" and b == "interaction") or (a == "raw" and b == "branch_interaction")
                ):
                    print(
                        split,
                        target,
                        b,
                        *[round(rec[k], 7) for k in ["ref_brier", "brier", "series_low", "series_high"]],
                        flush=True,
                    )


def alerts(rows, fr, law, labels, m):
    for target, cut in dict(fire=0.5, kill=0.3, initiate=0.3, answer_kill=0.1, reverse=0.03).items():
        y = labels[target]
        for model in ["raw", "interaction"] + (["branch_interaction"] if target in {"reverse", "answer_kill"} else []):
            p = law[target][model]
            cand = np.flatnonzero(p >= cut)
            if not len(cand):
                continue
            # First qualifying pause per round, highest probability at a tie.
            order = cand[np.lexsort((-p[cand], m["tick"][cand], m["group"][cand]))]
            a = order[np.unique(m["group"][order], return_index=True)[1]]
            hit = a[y[a]]
            when = m["f1"] if target == "fire" else m["k1"]
            rows.append(
                dict(
                    split="strict",
                    scope="first_alert",
                    target=target,
                    model=model,
                    n=len(a),
                    positives=len(hit),
                    expected=p[a].sum(),
                    threshold=cut,
                    lead_ticks=np.median(when[hit]) if hit.size else None,
                    event_one_s=(when[hit] >= 64).sum(),
                    clean_one_s=(m["lead"][hit] >= 64).sum(),
                    rival_kills=(m["k2"][a] <= 192).sum(),
                    series_n=fr.iloc[a].series.nunique(),
                )
            )
            print(
                "call",
                target,
                model,
                len(a),
                len(hit),
                round(p[a].sum(), 2),
                "lag",
                np.median(when[hit]) if hit.size else None,
            )
    for key in ["fresh", "rival", "cool", "scope", "stop"]:
        flag = m[key] < 64 if key == "rival" else m[key] > 0
        for name, base in [("any", np.ones(len(flag), bool)), ("line", m["line"] > 0)]:
            for value in [False, True]:
                a = base & (flag == value)
                rows.append(
                    dict(
                        split="strict",
                        scope="audit_" + name,
                        target=key,
                        model=str(value),
                        n=a.sum(),
                        series_n=fr.iloc[a].series.nunique(),
                        **{k: v[a].sum() for k, v in labels.items()},
                        gun_in=(m["h2"][a] < m["h1"][a]).sum(),
                        ready_fire=law["fire"]["interaction"][a].sum(),
                        raw_fire=law["fire"]["raw"][a].sum(),
                        raw_kill=law["kill"]["raw"][a].sum(),
                        ready_kill=law["kill"]["interaction"][a].sum(),
                    )
                )
    for key in ["answer_kill", "reverse"]:
        idx = np.flatnonzero(labels[key])
        for j in idx[np.argsort(-law[key]["interaction"][idx])[:4]]:
            print(
                "replay",
                key,
                fr.iloc[j].pair,
                fr.iloc[j]["map"],
                fr.iloc[j]["round"],
                *[
                    round(float(m[k][j]), 2)
                    for k in [
                        "r",
                        "tick",
                        "i",
                        "j",
                        "scope",
                        "cool",
                        "stop",
                        "line",
                        "f1",
                        "f2",
                        "h1",
                        "h2",
                        "k1",
                        "dist",
                    ]
                ],
                *[round(float(law[z][b][j]), 4) for z in ["fire", "kill", key] for b in ["raw", "interaction"]],
            )


def main():
    fr, x, forms, labels, meta, plan = samples()
    rows = []
    for split, cv in plan.items():
        seen, law = forecast(x, forms, labels, cv)
        assert seen.all()
        product(law, x, forms, labels, cv)
        evaluate(rows, split, fr, law, labels, meta)
        if split == "strict":
            alerts(rows, fr, law, labels, meta)
    pd.DataFrame(rows).to_csv(OUT / "diasporecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
