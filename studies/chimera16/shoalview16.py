"""Predict paired action with the current C4 carrier before a plant.

All Reedview development candidates. c is the current carrier and j is
a live T teammate, not necessarily intending to escort or still paired
later. Follow both original players through any handoff. Near requires
gap <=900 XYZ units with carrier outside zone, C4 not active. Quiet adds
no gunfire, HP drop or sampled enemy screen contact for either over one
second. Inputs assume friendly telemetry and public counts. No unseen
opponent positions or identities enter predictions.

Require no personal gunfire, opposing HP exchange, opposing kill, death
or plant involving the pair in ticks +1..63. Earlier events are failures.
Horizon always ends at +640, round end or strictly before plant, whichever
is earliest. Clash means either T deals or takes opposing firearm HP.
Action adds gunfire by either. Unique requires one of the two Ts and a
single opposing counterpart in that first HP event. Either party may deal
first. Holder_first and Escort_first refer only to that pair.

Response window is ticks +1..64 after impact within the same horizon.
Joined requires the other T to fire a gun in that window. Alone is Unique
without Joined. Fresh also requires no partner discharge in −63..0.
Back requires the partner to deal firearm HP to the same opponent. Linked
adds reverse HP, and Clean_back requires dealing before receiving from
that opponent. Down means the first participant dies by gun in 0..64,
Trade requires that opponent to kill them by gun and the partner to kill
that opponent by gun strictly later in 1..64. Both means Back without
Down. Pair_death allows any death of either before horizon. Nonresponse
can include limited exposure, death, missed shots or other engagements.

Direct estimates are independent clipped ridge scores. Base includes
Reedview motion, role, equipment and activity. Align adds angle and
relative motion, Stale shifts this back one second and Wrong substitutes
a cyclic live nonholder. Load adds current equipment classes, timers
and interactions, Lag uses the previous half-second, Sub replaces escort
with the cyclic peer. Load augments readiness already in Base. Step adds
anonymous unmatched step bin occupancy, Old lags it one second, Swap
substitutes the peer. Peer falls back to self if no alternative. A cue is
a replay proxy, not evidence of perception or intent. Readiness assumes
a loaded gun classification, no reload and <=1 tick estimated wait using
Havenview timer conversions. These estimates cannot establish what action
was physically possible or whether a response was triggered by the event.

Refits exclude both teams, tournament and map. Factor multiplies estimated
lead by conditional activity, then for responses by the training-only
conditional forecast given Unique. Simple skips the lead decomposition.
Roles further splits by which T participates first. Lagfactor and Wrongfactor
use Old and Swap respectively. Bare uses Align. Conditioning masks apply to
training only and prospective alerts use every eligible pair. Given and
Full evaluate conditional predictions on Unique and Unique with one second
left respectively. Positive gain means lower Brier versus reference.

First alerts use earliest threshold crossing per round then highest score,
lowest j. Lead is median seconds to earliest tracked event and Delay to
target among successes, using impact time for Alone. Calibration bounds
cover observed minus predicted. First_holder specifically requires carrier
first and the escort to fulfill the response. Late_reply counts Fresh at
+9..64, with lead to impact. Limited counts Alone cases cut short.

Retrospective timing diagnostic. Timeline by8 to by64 are cumulative
partner gunfire counts. Locked compares the partner's loaded timer wait
at forecast against impact delay plus 1 tick or plus 16 ticks. Cadence
compares any shot by the partner within −127..−64, −63..0 and +1..64
at the same Unique impacts with full follow-up and >=191 ticks lead.
The requirement of first HP constrains the preceding shot windows.

Carrier contrasts responding escorts at the same carrier-first snapshot,
averaging within each side of each mixed group then weighting clocks
equally. Complete also requires full follow-up and Silent additionally
excludes recent partner firing. Close <=250, Unavailable means unknown,
knife, utility or C4. Gain is rate difference and Estimate the predicted
difference. Rank compares first responder when there are >=2 potential
helpers and a unique earliest responder. Ties receive fractional credit.
Response conditions on Unique, Role on holder first, Joint is factored
unconditional, Forecast direct. Rank_round keeps the earliest Complete
multi-escort snapshot per round before requiring a response. Rank_controls
uses the named input control refitted for the same role. These are not
prospective success rates. Pointwise 95% intervals resample series holding
forecasts fixed. Exploratory comparisons include overlapping clocks.

Local NPZ follows Reedview order. Raw delays to earliest and impact refer
to the forecast. Reply, Return_lag, Died, Lost, Kill, Back_first and
Teammate_died refer to impact. Missing delays 999, missing slots −1.
These fields and next participants, prior firing at impact and available
follow-up are outcome-only. Unprefixed scores are Direct. Given and
if_holder are conditional. Holder_back and Holder_joined are prospective."""

import numpy as np
import pandas as pd
from bayview16 import fit
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from marshview16 import first
from reedview16 import data as reed
from rotateroute16 import bootstrap


def labels(d, t):
    r, j, c, ix = t["r"], t["j"], t["c"], t["ix"]
    with np.load(OUT / "reedview-local.npz") as a, np.load(OUT / "quayview-local.npz") as b:
        for key in ["r", "j", "c", "ix"]:
            np.testing.assert_array_equal(t[key], a[key])
        for key in ["r", "c", "plant_lag"]:
            np.testing.assert_array_equal(a[key], b[key][ix])
        plant = a["plant_lag"]
        earliest = np.minimum(a["first"], b["first"][ix])
        hold = np.minimum(b["lag"], b["outgoing"])[ix]
        escort = np.minimum(a["lag"], a["outgoing"])
        fired = np.minimum(b["shot"][ix], a["shot"])
        first_death = np.minimum(b["death"][ix], a["death"])
    impact = np.minimum(hold, escort)
    impact = np.where(impact < plant, impact, 999)
    who = np.where((impact < 999) & (hold != escort), np.where(hold < escort, c, j), -1)
    partner = np.where(who >= 0, np.where(who == j, c, j), -1)
    ready = earliest >= 64
    clash = ready & (impact < 999)
    action = clash | (ready & (fired < plant))
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    index = np.full(seq.max() + 1, len(d))
    np.minimum.at(index, seq, np.arange(len(d)))
    anchor = index[seq[r]]
    tick = clock(d)[r]
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[log[:, 4] == 1]
    assert np.all(np.diff(log[:, 0]) >= 0)
    limit = np.minimum.reduce([np.full(len(r), 640), plant - 1, round_limits(d)[r]])
    counterpart = np.full(len(r), -1)
    reply = np.full(len(r), 999)
    return_lag = reply.copy()
    prior = np.zeros(len(r), bool)
    lost = reply.copy()
    kill = reply.copy()
    died = reply.copy()
    teammate_died = reply.copy()
    back_first = reply.copy()
    opener_in = np.zeros(len(r), bool)
    opener_out = opener_in.copy()
    for key, idx in pd.Series(anchor).groupby(anchor).indices.items():
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        z = log[lo:hi]
        for k in idx[who[idx] >= 0]:
            event = tick[k] + impact[k]
            a, b = np.searchsorted(z[:, 1], [event - 63, event + min(65, limit[k] - impact[k] + 1)])
            _, when, src, dst, _, kind, hp = z[a:b].T
            lag = when - event
            i = who[k]
            mate = partner[k]
            hurt = (kind == 0) & (hp > 0)
            forward = hurt & (src == i) & (dst >= 5) & (lag == 0)
            incoming = hurt & (dst == i) & (src >= 5) & (lag == 0)
            foe = np.unique(np.r_[dst[forward], src[incoming]])
            assert len(foe)
            if len(foe) != 1:
                continue
            e = foe[0]
            counterpart[k] = e
            opener_in[k] = incoming.any()
            opener_out[k] = forward.any()
            shoot = (kind == 2) & (src == mate)
            prior[k] = (shoot & (lag <= 0)).any()
            reply[k] = lag[shoot & (lag > 0)].min(initial=999)
            injure = hurt & (src == mate) & (dst == e)
            return_lag[k] = lag[injure & (lag > 0)].min(initial=999)
            back_first[k] = lag[hurt & (src == e) & (dst == mate) & (lag > 0)].min(initial=999)
            dead = (kind == 1) & (lag >= 0)
            died[k] = lag[dead & (dst == i)].min(initial=999)
            teammate_died[k] = lag[dead & (dst == mate)].min(initial=999)
            lost[k] = lag[dead & (dst == i) & (src == e)].min(initial=999)
            kill[k] = lag[dead & (dst == e) & (src == mate) & (lag > 0)].min(initial=999)
    unique = clash & (counterpart >= 0)
    joined = unique & (reply <= 64)
    back = unique & (return_lag <= 64)
    down = unique & (died <= 64)
    full = unique & (impact + 64 <= limit)
    trade = unique & (lost < kill) & (kill <= 64)
    assert np.all(trade <= down)
    assert np.all(back <= joined)
    y = dict(
        action=action,
        clash=clash,
        joined=joined,
        alone=unique & ~joined,
        fresh=joined & ~prior,
        back=back,
        down=down,
        trade=trade,
        unique=unique,
        linked=back | (unique & (back_first <= 64)),
        hurt=unique & opener_in,
        clean_back=back & (return_lag < back_first),
        escort_first=unique & (who == j),
        holder_first=unique & (who == c),
        both=back & ~down,
        early=~ready,
        pair_death=ready & (first_death < plant),
    )
    u = dict(
        earliest=earliest,
        impact=impact,
        who=who,
        partner=partner,
        counterpart=counterpart,
        reply=reply,
        return_lag=return_lag,
        prior=prior,
        lost=lost,
        kill=kill,
        died=died,
        teammate_died=teammate_died,
        opener_in=opener_in,
        opener_out=opener_out,
        back_first=back_first,
        full=full,
        limit=limit,
        fired=fired,
        plant_lag=plant,
    )
    return y, u


def inputs(d, h):
    t, x, plans = reed(d, h)
    r, c, j = t["r"], t["c"], t["j"]
    live = h[r, -1, :5, 5] > 0
    row = np.arange(len(r))
    order = (j[:, None] + np.arange(1, 6)) % 5
    eligible = live & (np.arange(5) != c[:, None])
    peer = order[row, eligible[row[:, None], order].argmax(1)]
    with np.load(OUT / "reticleraw-local.npz") as z:
        where = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][where], r)
        raw = z["x"][where][:, [0, -1], :5]
    gear = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -2:, :5]
    loaded = (gear[..., 0] >= 4) & (gear[..., 1] > 0) & (gear[..., 2] == 0)
    wait = np.fmax(raw[:, :, :, 3] / 2 - raw[:, :, :, 0] * 64, (raw[:, :, :, 4] - raw[:, :, :, 0]) * 64)
    good = loaded & (wait <= 1)
    delay = np.where(loaded, np.nan_to_num(wait).clip(0, 128), 0)
    np.testing.assert_array_equal(good[row, -1, j], t["armed"])
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        idx = np.full((len(d), 10), -1)
        idx[z["r"], z["j"]] = np.arange(len(z["r"]))
        bins = z["bits"][idx[r, :5]].sum(3) * live[:, :, None]
    gap = t["gap"]
    close = np.exp(-gap / 400)

    def align(slot, age):
        u = h[r, -1 - age, slot]
        v = h[r, -1 - age, c]
        x = u[:, :2] - v[:, :2]
        step = u[:, :2] - h[r, -3 - age, slot, :2]
        carry = v[:, :2] - h[r, -3 - age, c, :2]
        alpha = np.deg2rad(u[:, 3])
        beta = np.deg2rad(v[:, 3])
        aim = np.c_[np.cos(alpha), np.sin(alpha)]
        other = np.c_[np.cos(beta), np.sin(beta)]
        common = np.cos(alpha - beta)

        def distance(z):
            return np.linalg.norm(z, axis=1)

        def dot(a, b):
            return (a * b).sum(1)

        ray = np.exp(-distance(x + 600 * (aim - other)) / 500)
        course = np.exp(-distance(x + step - carry) / 400)
        heading = dot(x, other) / 500
        return np.c_[
            close * common,
            common,
            ray,
            course,
            course * ray,
            course * common,
            dot(step, carry) / 62500,
            distance(step - carry) / 250,
            heading.clip(-2, 2),
            close * heading,
            close * dot(x, aim) / 500,
            ray * (heading > 0),
        ]

    def load(slot, age):
        a = good[row, age, slot]
        b = good[row, age, c]
        mine = delay[row, age, slot] / 64
        carrier = delay[row, age, c] / 64
        away = gear[row, age, slot, 0] <= 3
        util = gear[row, age, c, 0] == 2
        return np.c_[
            mine,
            carrier,
            away,
            util,
            a,
            b,
            a & b,
            close * a * b,
            close * mine,
            close * carrier,
            close * away,
            close * util,
            mine > 0,
            carrier > 0,
        ]

    def step(slot, age):
        left = bins[row, slot, age : age + 2] / 4
        right = bins[row, c, age : age + 2] / 4
        return np.c_[
            left,
            right,
            left * right,
            left[:, 0] * right[:, 1],
            left[:, 1] * right[:, 0],
            close[:, None] * left,
            close[:, None] * right,
        ]

    baseline = x[:, plans["motion"]]
    blocks = dict(
        base=baseline,
        align=align(j, 0),
        stale=align(j, 2),
        wrong=align(peer, 0),
        load=load(j, -1),
        lag=load(j, 0),
        sub=load(peer, -1),
        step=step(j, 0),
        old=step(j, 2),
        swap=step(peer, 0),
    )
    cols = {}
    start = 0
    for name, b in blocks.items():
        cols[name] = np.arange(start, start + b.shape[1])
        start += b.shape[1]

    def build(*parts):
        return np.concatenate([cols["base"], *[cols[k] for k in parts]])

    specs = dict(base=build())
    for name in ["align", "stale", "wrong"]:
        specs[name] = build(name)
    for name in ["load", "lag", "sub"]:
        specs[name] = build("align", name)
    for name in ["step", "old", "swap"]:
        specs[name] = build("align", "load", name)
    with np.load(OUT / "quayview-local.npz") as f:
        t["carrier_quiet"] = f["quiet"][t["ix"]]
    t.update(
        holder_ready=good[row, -1, c],
        hold_wait=delay[row, -1, c],
        wait=delay[row, -1, j],
        hold_item=gear[row, -1, c, 0],
        hold_bins=bins[row, c, 0],
    )
    z = np.column_stack(list(blocks.values()))
    assert np.isfinite(z).all()
    return t, z, specs


def process(d, t, x, plans, y):
    from exactbridge16 import partners

    # Each conditioning mask applies only to training. Predict all
    # stages for every test pair before combining.
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(demo, return_index=True, return_inverse=True)
    folds = list(partners(d, r[ix], 0, "both", True))
    blocks = [np.flatnonzero(g == j) for j in range(len(ix))]
    stage_keys = ["joined", "fresh", "back", "down", "trade", "linked", "holder_first", "escort_first"]

    def refit(mask, keys, models):
        labels = np.column_stack([y[k] for k in keys]).astype(float)
        chunks = [a[mask[a]] for a in blocks]
        gram = np.stack([x[a].T @ x[a] for a in chunks])
        rhs = np.stack([x[a].T @ labels[a] for a in chunks])
        probs = {k: np.full(labels.shape, np.nan) for k in models}
        for train, test in folds:
            target = np.concatenate([blocks[i] for i in np.flatnonzero(test)])
            cov = gram[train].sum(0)
            goal = rhs[train].sum(0)
            for name in models:
                cols = plans[name]
                penalty = 20 * np.eye(len(cols))
                penalty[0, 0] = 0
                w = np.linalg.solve(cov[np.ix_(cols, cols)] + penalty, goal[cols])
                probs[name][target] = (x[np.ix_(target, cols)] @ w).clip(0, 1)
        assert all(np.isfinite(v).all() for v in probs.values())
        return {name: dict(zip(keys, values.T, strict=True)) for name, values in probs.items()}

    clean = refit(~y["early"], ["clash", "action", "unique"], ["step", "align", "old", "swap"])
    cond = refit(y["unique"], stage_keys, list(plans))
    roles = {name: refit(y[name], stage_keys[:6], ["step"])["step"] for name in ["holder_first", "escort_first"]}
    for name, values in refit(
        y["holder_first"], ["joined", "back"], ["base", "align", "load", "lag", "sub", "old", "swap"]
    ).items():
        roles[name] = values
    return clean, cond, roles


def combine(y, p, clean, cond, roles):
    direct = {key: dict(zip(y, v.T, strict=True)) for key, v in p.items()}
    result = {}
    for k in clean:
        a = direct[k]
        h = clean[k]
        c = cond[k]
        lead = 1 - a["early"]
        prob = lead * h["unique"]
        score = {name: lead * v for name, v in h.items()}
        score.update({name: prob * v for name, v in c.items()})
        score["alone"] = prob - score["joined"]
        result[k] = score
    q = result["step"]
    base = direct["step"]
    paired = {
        key: q["holder_first"] * roles["holder_first"][key] + q["escort_first"] * roles["escort_first"][key]
        for key in roles["holder_first"]
    }
    paired["alone"] = q["unique"] - paired["joined"]
    assert np.allclose(q["holder_first"] + q["escort_first"], q["unique"])
    # Same conditional response, different opportunity estimates.
    simple = {key: base["unique"] * v for key, v in cond["step"].items()}
    simple["alone"] = base["unique"] - simple["joined"]
    return direct, result, paired, simple


def evaluate(d, t, y, u, direct, stages, paired, simple, cond, rows):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    near = ~t["zone"] & ~t["drawn"] & (t["gap"] <= 900)
    quiet = near & t["quiet"] & t["carrier_quiet"]
    controls = [
        ("align", "base"),
        ("align", "stale"),
        ("align", "wrong"),
        ("load", "align"),
        ("load", "lag"),
        ("load", "sub"),
        ("step", "load"),
        ("step", "old"),
        ("step", "swap"),
    ]

    def compare(name, mask, probs, checks, keys):
        ci = bootstrap(d, r[mask])
        for key in keys:
            label = y[key][mask]
            for a, b in checks:
                if key not in probs[a] or key not in probs[b]:
                    continue
                score = probs[a][key][mask]
                base = probs[b][key][mask]
                err = (label - score) ** 2
                old = (label - base) ** 2
                rows.append(
                    dict(
                        scope=name,
                        target=key,
                        model=a,
                        ref=b,
                        n=len(label),
                        rate=label.mean(),
                        observed=label.sum(),
                        estimate=score.mean(),
                        brier=err.mean(),
                        baseline=old.mean(),
                        **ci(old - err),
                    )
                )

    keys = ["action", "clash", "joined", "alone", "fresh", "back", "down", "linked", "trade"]
    sources = dict(
        direct=direct["step"],
        factor=stages["step"],
        roles=paired,
        simple=simple,
        lagfactor=stages["old"],
        wrongfactor=stages["swap"],
        bare=stages["align"],
    )
    for name, mask in [("all", r >= 0), ("near", near), ("quiet", quiet)]:
        if name != "quiet":
            compare(name, mask, direct, controls, keys)
        compare(
            "prospect_" + name,
            mask,
            sources,
            [
                ("factor", "direct"),
                ("roles", "factor"),
                ("simple", "direct"),
                ("factor", "lagfactor"),
                ("factor", "wrongfactor"),
                ("factor", "bare"),
            ],
            keys,
        )
    for name, mask in [("given", near & y["unique"]), ("full", near & u["full"])]:
        compare(name, mask, cond, controls, ["joined", "fresh", "back", "down"])
    thresholds = dict(action=0.60, clash=0.50, joined=0.15, alone=0.40, back=0.05, down=0.25, fresh=0.10)
    for scope, mask in [("near", near), ("quiet", quiet)]:
        for key, cut in thresholds.items():
            for model in ["direct", "factor", "roles"]:
                if key not in sources[model]:
                    continue
                prob = sources[model][key]
                a = first(t, seq, mask & (prob >= cut), prob)
                if not len(a):
                    continue
                win = a[y[key][a]]
                base = u["impact"][win]
                if key == "action":
                    base = np.minimum(base, u["fired"][win])
                if key in ["joined", "fresh"]:
                    base = base + u["reply"][win]
                if key == "back":
                    base = base + u["return_lag"][win]
                if key == "down":
                    base = base + u["died"][win]
                ci = bootstrap(d, r[a])
                gap = ci(y[key][a] - prob[a])
                rows.append(
                    dict(
                        scope="first_" + scope,
                        target=key,
                        model=model,
                        cut=cut,
                        n=len(a),
                        rounds=len(np.unique(seq[mask])),
                        possible=len(np.unique(seq[mask & y[key]])),
                        observed=len(win),
                        false=len(a) - len(win),
                        rate=len(win) / len(a),
                        estimate=prob[a].mean(),
                        brier=np.mean((prob[a] - y[key][a]) ** 2),
                        cal_low=gap["low"],
                        cal_high=gap["high"],
                        series=gap["series"],
                        lead=np.median(u["earliest"][win]) / 64 if len(win) else np.nan,
                        delay=np.median(base) / 64 if len(win) else np.nan,
                        full=u["full"][a].sum(),
                        none=(u["earliest"][a] == 999).sum(),
                        **{k: v[a].sum() for k, v in y.items()},
                    )
                )


def audit(d, t, y, u, direct, stages, paired, simple, cond, rows, roles):
    r = t["r"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    near = ~t["zone"] & ~t["drawn"] & (t["gap"] <= 900)
    unique = near & y["unique"]
    escort = u["who"] == t["j"]
    ready = np.where(escort, t["holder_ready"], t["armed"])
    wait = np.where(escort, t["hold_wait"], t["wait"])
    gap = t["gap"]
    groups = dict(
        all=unique,
        full=unique & u["full"],
        no_prior=unique & ~u["prior"],
        prior=unique & u["prior"],
        early=unique & (u["impact"] <= 192),
        late=unique & (u["impact"] > 192),
        ready=unique & ready,
        other=unique & ~ready,
        close=unique & (gap <= 250),
        middle=unique & (gap > 250) & (gap <= 500),
        far=unique & (gap > 500),
        holder=near & y["holder_first"],
        escort=near & y["escort_first"],
    )
    for name, mask in groups.items():
        rows.append(
            dict(
                scope="timeline",
                model=name,
                n=mask.sum(),
                rounds=len(np.unique(seq[mask])),
                **{k: v[mask].sum() for k, v in y.items()},
                **{f"by{limit}": (u["reply"][mask] <= limit).sum() for limit in [8, 16, 32, 64]},
                full=u["full"][mask].sum(),
                locked=(wait[mask] > u["impact"][mask] + 1).sum(),
                locked16=(wait[mask] > u["impact"][mask] + 16).sum(),
                rate=y["joined"][mask].mean(),
                estimate=cond["step"]["joined"][mask].mean(),
            )
        )
    # Use equally long adjacent shot windows. The earliest eligible
    # comparison starts at forecast+64, beyond the disqualifying time.
    matched = u["full"] & near & (u["impact"] >= 191)
    all_groups = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    index = np.full(all_groups.max() + 1, len(d))
    np.minimum.at(index, all_groups, np.arange(len(d)))
    log = np.load(OUT / "popfire-local.npz")["events"]
    by = log[(log[:, 4] == 1) & (log[:, 5] == 2) & (log[:, 2] >= 0)]
    fire = np.sort((by[:, 0] * 10 + by[:, 2]) * 10**8 + by[:, 1])
    end = (index[seq] * 10 + u["partner"]) * 10**8 + clock(d)[r] + u["impact"]

    def burst(at):
        return np.searchsorted(fire, end + at + 1) > np.searchsorted(fire, end + at - 63)

    old, prior, post = burst(-64), burst(0), burst(64)
    np.testing.assert_array_equal(prior[matched], u["prior"][matched])
    np.testing.assert_array_equal(post[matched], y["joined"][matched])
    for term, mask in dict(
        all=matched,
        close=matched & (gap <= 250),
        far=matched & (gap > 500),
        holder=matched & ~escort,
        escort=matched & escort,
    ).items():
        ci = bootstrap(d, r[mask])
        for ref, a, b in [("prior", post, prior), ("older", prior, old)]:
            rows.append(
                dict(
                    scope="cadence",
                    target=term,
                    model="post" if ref == "prior" else "prior",
                    ref=ref,
                    n=mask.sum(),
                    observed=a[mask].sum(),
                    rate=a[mask].mean(),
                    baseline=b[mask].mean(),
                    **ci(a[mask].astype(float) - b[mask]),
                )
            )
    # Compare possible helpers at the SAME carrier contact. Require
    # that carrier, rather than this particular escort, is first.
    for name, mask in [
        ("carrier", near & y["holder_first"]),
        ("complete", near & y["holder_first"] & u["full"]),
        ("silent", near & y["holder_first"] & u["full"] & ~u["prior"]),
    ]:
        idx = np.flatnonzero(mask)
        group, inv, cnt = np.unique(r[idx], return_inverse=True, return_counts=True)
        assert np.all(u["impact"][idx] == np.repeat(u["impact"][idx[np.r_[0, cnt.cumsum()[:-1]]]], cnt))
        tests = dict(
            ready=t["armed"],
            aligned=t["aligned"],
            nearest=t["nearest"],
            step=t["bins"] > 0,
            unavailable=t["item"] <= 3,
            close=gap <= 250,
            ahead=t["ahead"],
            quiet=t["quiet"],
        )
        for term, flag in tests.items():
            z = flag[idx]
            count = np.bincount(inv, z)
            mixed = (count > 0) & (count < cnt)

            def difference(v, inv=inv, count=count, cnt=cnt, z=z, mixed=mixed, idx=idx):
                left = np.bincount(inv, z * v[idx])[mixed] / count[mixed]
                right = np.bincount(inv, (~z) * v[idx])[mixed] / (cnt - count)[mixed]
                return left, right

            ci = bootstrap(d, group[mixed])
            for target in ["joined", "fresh", "back", "trade"]:
                a, b = difference(y[target])
                pred, ref = difference(cond["step"][target])
                rows.append(
                    dict(
                        scope=name,
                        target=target,
                        model=term,
                        n=mixed.sum(),
                        rate=a.mean(),
                        baseline=b.mean(),
                        estimate=(pred - ref).mean(),
                        **ci(a - b),
                    )
                )
        multi = cnt >= 2
        for target in ["joined", "back"]:
            label = y[target][idx]
            delay = u["reply" if target == "joined" else "return_lag"][idx]
            when = np.full(len(group), 999)
            np.minimum.at(when, inv, delay)
            win = (delay == when[inv]) & label
            valid = multi & (np.bincount(inv, win) == 1)
            ci = bootstrap(d, group[valid])
            scores = dict(
                uniform=np.zeros(len(idx)),
                nearest=-gap[idx],
                response=cond["step"][target][idx],
                role=roles["holder_first"][target][idx],
                joint=stages["step"][target][idx],
                forecast=direct["step"][target][idx],
            )
            scores.update(
                {
                    "holder_" + term: roles[term][target][idx]
                    for term in ["base", "align", "load", "lag", "sub", "old", "swap"]
                }
            )
            correct = {}
            for model, v in scores.items():
                best = np.full(len(group), -np.inf)
                np.maximum.at(best, inv, v)
                picked = v == best[inv]
                credit = np.bincount(inv, win & picked) / np.bincount(inv, picked)
                correct[model] = credit[valid]
            for model in ["nearest", "response", "role", "joint", "forecast"]:
                for refname in ["uniform", "nearest"]:
                    if refname == model:
                        continue
                    a, b = correct[model], correct[refname]
                    rows.append(
                        dict(
                            scope="rank_" + name,
                            target=target,
                            model=model,
                            ref=refname,
                            n=len(a),
                            eligible=multi.sum(),
                            rate=a.mean(),
                            baseline=b.mean(),
                            **ci(a - b),
                        )
                    )
            if name == "complete":
                for refname in ["base", "align", "load", "lag", "sub", "old", "swap"]:
                    a, b = correct["role"], correct["holder_" + refname]
                    rows.append(
                        dict(
                            scope="rank_controls",
                            target=target,
                            model="role",
                            ref=refname,
                            n=len(a),
                            eligible=multi.sum(),
                            rate=a.mean(),
                            baseline=b.mean(),
                            **ci(a - b),
                        )
                    )
                # Remove repeated opportunities by taking the earliest
                # eligible multi-escort carrier exposure per round, even
                # if it lacks a qualifying responder.
                first_contact = np.zeros(len(group), bool)
                loc = np.flatnonzero(multi)
                first_contact[loc[np.unique(seq[group[loc]], return_index=True)[1]]] = True
                at = first_contact[valid]
                smaller = bootstrap(d, group[valid][at])
                a, b = correct["role"][at], correct["nearest"][at]
                rows.append(
                    dict(
                        scope="rank_round",
                        target=target,
                        model="role",
                        ref="nearest",
                        n=len(a),
                        eligible=first_contact.sum(),
                        rate=a.mean(),
                        baseline=b.mean(),
                        **smaller(a - b),
                    )
                )
    # No conditioning on an observed opportunity at the time of selection.
    for key, cuts in [("back", [0.02, 0.03, 0.05]), ("joined", [0.05, 0.08, 0.10])]:
        score = stages["step"]["holder_first"] * roles["holder_first"][key]
        outcome = y["holder_first"] & y[key]
        for cut in cuts:
            a = first(t, seq, near & (score >= cut), score)
            if len(a) == 0:
                continue
            k = a[outcome[a]]
            ci = bootstrap(d, r[a])
            gapstat = ci(outcome[a] - score[a])
            rows.append(
                dict(
                    scope="first_holder",
                    target=key,
                    model="role",
                    cut=cut,
                    n=len(a),
                    observed=len(k),
                    rate=len(k) / len(a),
                    estimate=score[a].mean(),
                    false=len(a) - len(k),
                    holder_first=y["holder_first"][a].sum(),
                    lead=np.median(u["impact"][k]) / 64 if len(k) else np.nan,
                    cal_low=gapstat["low"],
                    cal_high=gapstat["high"],
                )
            )
    # Fixed prospective alerts. How much rescue is delayed beyond times
    # consistent with an ongoing exchange?
    for model, key, cut in [
        ("direct", "joined", 0.15),
        ("factor", "joined", 0.15),
        ("factor", "clash", 0.5),
        ("factor", "alone", 0.4),
    ]:
        prob = (direct if model == "direct" else stages)["step"][key]
        a = first(t, seq, near & (prob >= cut), prob)
        later = y["fresh"] & (u["reply"] > 8)
        rows.append(
            dict(
                scope="late_reply",
                target=key,
                model=model,
                cut=cut,
                n=len(a),
                **{k: v[a].sum() for k, v in y.items()},
                after8=later[a].sum(),
                fresh_back=(y["back"][a] & later[a]).sum(),
                full=u["full"][a].sum(),
                limited=(y["alone"][a] & ~u["full"][a]).sum(),
                lead=np.median(u["impact"][a[later[a]]]) / 64,
            )
        )


def run():
    d, h = development()[:2]
    t, x, specs = inputs(d, h)
    y, u = labels(d, t)
    p = fit(d, t["r"], x, np.column_stack(list(y.values())), specs)
    clean, cond, roles = process(d, t, x, specs, y)
    direct, stages, paired, simple = combine(y, p, clean, cond, roles)
    rows = []
    evaluate(d, t, y, u, direct, stages, paired, simple, cond, rows)
    audit(d, t, y, u, direct, stages, paired, simple, cond, rows, roles)
    pd.DataFrame(rows).to_csv(OUT / "shoalview.csv", index=False, float_format="%.9g")
    fields = {k: p["step"][:, idx] for idx, k in enumerate(y)}
    fields.update({"factor_" + k: v for k, v in stages["step"].items()})
    fields.update({"paired_" + k: v for k, v in paired.items()})
    fields.update({"given_" + k: v for k, v in cond["step"].items()})
    for key in ["back", "joined"]:
        fields["if_holder_" + key] = roles["holder_first"][key]
        fields["holder_" + key] = stages["step"]["holder_first"] * roles["holder_first"][key]
    np.savez_compressed(OUT / "shoalview-local.npz", **t, **fields, **u)


if __name__ == "__main__":
    run()
