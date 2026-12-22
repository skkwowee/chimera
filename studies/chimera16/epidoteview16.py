"""Epidote. Early warning of the next firearm casualty on Citrine pauses.

Primary target: name the friendly participant, killer or victim, in the
first death in the next five seconds. Require a unique opposing firearm
kill and >=32 ticks before any discharge or opposing firearm HP. No
retrospective exclusions for deaths, early action, missing events, ties
or short rounds. Repeat for 64 ticks. A trade is another player on the
victim side killing that killer with a firearm within the following two
seconds, even if other deaths intervene. Role refers to the original
kill, never to the subsequent trader. One second = 64 demo ticks.

Friendly history and estimated observations only. Citrine development
pauses 32 ticks after a kill, no current enemy on estimated friendly
screen. Anonymous step and gun reports are distance and masking proxies,
not measured hearing. Public roster, friendly gear, prior screen and
static movement probes. No unseen enemy identity or position inputs. Quiet means no recent
friendly discharge or anonymous gun report in ticks 1..32 after the
kill. Death or damage outside the trade window cannot affect inputs.

Direct separately fits a ridge probability of each timely label from
team means and maxima, then conditional shares from centered living
player features (penalties 55, 35). Body drops anonymous reports.
Public adds live counts and plant state to direct event prediction.
Split multiplies the estimated chance of waiting by the chance of a
unique qualifying death given wait and allocates direct role shares.
For directional split use 50:50, for trades use conditional trade risk
among all qualifying gun casualties before requiring warning time.

Primary: stacked vs direct summed Brier on the named participant or
none, at 32 ticks minimum warning. For each outer training set we
refit base models in five inner folds holding out whole series and
train a logistic correction to the mean of direct and split hazard,
plus softmax allocation using inner predicted shares, friendly activity
and estimated screen opportunities. Stack also estimates victim and
trade probabilities conditional on each possible participant. All
conditional fits use labels solely in training. Rate and role replace
one component of direct at a time. Basic uses fewer softmax inputs.
At evaluation only the full outer training pool supplies base models.

Strict excludes both teams, map and event. Teams permits the same map,
maps excludes map alone. Windows overlap. Gains compare reference minus
model loss; intervals resample series with predictions fixed. Rate
column reports binary event Brier, ignoring actor. First calls use
chronological earliest crossing per round and side, thresholds matching
a fraction of eligible training rounds using inner scores after fitting
the correction. No held quantiles. Coverage can shift. Call gains are
precision changes against direct for the same task. Warning and lag
are median seconds to gun contact (capped by kill) and death on hits.
Only call rows' kill, trade, full (>=1s) and won counts condition on
correct calls. Early, wrong actor and absent need not exhaust misses
on narrower tasks. Printed anonymous slots one-based, zero missing.
Secondary contrasts exploratory. No causal interpretation.
"""

import numpy as np
import pandas as pd
from citrinebank16 import load
from dolomiteview16 import choose, cutoff, fit_offset, intervals
from history16 import OUT, development
from rotateroute16 import bootstrap

HORIZONS = (32, 64)
BUDGETS = (0.10, 0.25)


def outcomes(d, z):
    r, g, i = z["r"], z["g"], z["slot"]
    # Public live counts and plant status at the forecast. Read no
    # opposing movement, inventory, health totals or hidden locations.
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            parts.append((f["kills"][:, :2], f["x"][:, 7, :][:, :, [5, 13]]))
    ix = pd.MultiIndex.from_arrays(np.concatenate([p[0] for p in parts]).T)
    use = ~ix.duplicated(keep=False)
    ind = ix[use].get_indexer(pd.MultiIndex.from_arrays([r, z["tick"] - 32]))
    assert ind.min() >= 0
    frame = np.concatenate([p[1] for p in parts])[use][ind]
    np.testing.assert_allclose(frame[g, i, 0] / 100, z["x"][:, 5])
    n = z["size"]
    live = frame[..., 0] > 0
    mine = np.arange(10)[None, :] // 5 == z["side"][:, None]
    assert np.array_equal((live & mine).sum(1), n)
    opp = (live & ~mine).sum(1)
    assert opp.min() >= 1
    bomb = frame[np.arange(len(r)), i[n.cumsum() - n], 1] > 0
    z["public"] = np.c_[
        opp / 5,
        np.eye(6)[opp][:, 1:],
        np.eye(6)[n][:, 2:],
        n > opp,
        n == opp,
        bomb,
        bomb * (n - opp) / 4,
        bomb * (n + opp) / 10,
    ]
    z["opponents"] = opp
    z["planted"] = bomb
    raw = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    name, other = np.full((2, len(r)), -1)
    kill_time, trade_time, lead = np.full((3, len(r)), 999)
    give, tied = np.zeros((2, len(r)), bool)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, u, v, gun, kind, dmg = raw[a:b].T
        dt = tick - z["tick"][k]
        rival = (u >= 0) & (v >= 0) & (u // 5 != v // 5)
        weapon = gun == 1
        future = (dt > 0) & (dt <= 320)
        hp = (kind == 0) & rival & (dmg > 0)
        lead[k] = dt[weapon & future & ((kind == 2) | hp)].min(initial=999)
        death = (kind == 1) & future
        if not death.any():
            continue
        when = dt[death].min()
        ix = np.flatnonzero(death & (dt == when))
        if len(ix) != 1:
            tied[k] = True
            continue
        first = ix[0]
        if not (rival[first] and weapon[first]):
            continue
        attacker = u[first]
        victim = v[first]
        give[k] = attacker // 5 == z["side"][k]
        name[k], other[k] = (attacker, victim) if give[k] else (victim, attacker)
        kill_time[k] = when
        next_death = (kind == 1) & (dt > when) & (dt <= when + 128) & (v == attacker)
        if next_death.any():
            trade = next_death & weapon & rival & (u != victim)
            trade_time[k] = dt[trade].min(initial=999)
    live = np.zeros((len(r), 10), bool)
    live[g, i] = True
    event = name >= 0
    assert live[np.flatnonzero(event), name[event]].all()
    lead = np.minimum(lead, kill_time)
    group = np.unique(r * 2 + z["side"], return_inverse=True)[1]
    order = np.lexsort((z["tick"], group))
    assert np.all((np.diff(group[order]) != 0) | (np.diff(z["tick"][order]) > 0))
    z.update(
        group=group,
        order=order,
        series=d.series.to_numpy()[r],
        who=name,
        enemy=other,
        dead=kill_time,
        traded=trade_time < 999,
        reply=trade_time,
        give=give,
        warning=lead,
        death=event,
        tied=tied,
    )
    print("pauses", len(r), "kill", event.sum(), "ties", tied.sum(), "trade", (trade_time < 999).sum(), flush=True)
    for h in HORIZONS:
        clean = event & (lead >= h)
        print(h, clean.sum(), give[clean].sum(), z["traded"][clean].sum(), flush=True)


def statistics(d, z):
    r, g, i, n = z["r"], z["g"], z["slot"], z["size"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, b = np.unique(demo, return_index=True, return_inverse=True)
    x = z["form_full"].astype(float)
    start = n.cumsum() - n
    mean = np.add.reduceat(x, start, axis=0) / n[:, None]
    pooled = np.c_[mean, np.maximum.reduceat(x, start, axis=0)[:, 4:]]
    body = z["form_motion"].astype(float)
    avg = np.add.reduceat(body, start, axis=0) / n[:, None]
    no_sound = np.c_[avg, np.maximum.reduceat(body, start, axis=0)[:, 4:]]
    dead = z["death"]

    def make(X, y, eligible, groups, reg, intercept):
        ids = np.flatnonzero(eligible)
        ids = ids[np.argsort(groups[ids], kind="stable")]
        chunks = np.split(ids, np.searchsorted(groups[ids], np.arange(1, len(idx))))
        xx = np.stack([X[q].T @ X[q] for q in chunks])
        xy = np.stack([X[q].T @ y[q] for q in chunks])
        penalty = np.eye(X.shape[1]) * reg
        if intercept:
            penalty[0, 0] = 0

        def apply(train, test):
            w = np.linalg.solve(xx[train].sum(0) + penalty, xy[train].sum(0))
            return X[test] @ w

        return apply

    tasks = [dead, z["traded"], z["target_screen"], z["target_survive"]]
    chosen = (i == z["who"][g]) - 1 / n[g]
    observer = (i == z["name"][g]) - 1 / n[g]
    role = dict(
        any=make(x - mean[g], chosen, dead[g], b[g], 35, False),
        sight=make(x - mean[g], observer, z["target_screen"][g], b[g], 35, False),
    )
    conditional = {}
    for h in HORIZONS:
        wait = z["warning"] >= h
        event = dead & wait
        tasks.extend([wait, event, event & z["traded"], event & ~z["give"]])
        for kind, outcome in (
            ("victim", event & ~z["give"]),
            ("trade", event & z["traded"]),
            ("killer", event & z["give"]),
        ):
            role[kind + str(h)] = make(x - mean[g], chosen, outcome[g], b[g], 35, False)
        conditional[h] = make(pooled, dead.astype(float), wait, b, 55, True)
        role[h] = make(x - mean[g], chosen, event[g], b[g], 35, False)
        role["body" + str(h)] = make(body - avg[g], chosen, event[g], b[g], 35, False)
    labels = np.column_stack(tasks).astype(float)
    killer = make(
        pooled,
        np.column_stack([dead & z["give"] & (z["warning"] >= h) for h in HORIZONS]).astype(float),
        r >= 0,
        b,
        55,
        True,
    )
    rate = make(pooled, labels, r >= 0, b, 55, True)
    plain = make(no_sound, labels, r >= 0, b, 55, True)
    roster = make(np.c_[pooled, z["public"]], labels.astype(float), r >= 0, b, 55, True)
    trade = make(pooled, z["traded"].astype(float), dead, b, 55, True)

    def predict(train, test, rates, shares):
        mask = train[idx]
        assert np.array_equal(mask[b], train)
        assert not np.intersect1d(b[train], b[test]).size
        rates[test] = np.c_[
            rate(mask, test),
            plain(mask, test),
            trade(mask, test),
            conditional[32](mask, test),
            conditional[64](mask, test),
            roster(mask, test),
            killer(mask, test),
        ].clip(0.001, 0.999)
        use = test[g]
        j = g[use]
        for key, model in role.items():
            v = (model(mask, use) + 1 / n[j]).clip(0.005, 1)
            shares[key][use] = v / np.bincount(j, v)[j]

    def nested(train, test):
        series = z["series"]
        order = np.unique(series[train])
        np.random.default_rng(52).shuffle(order)
        done = np.zeros(len(r), bool)
        rates = np.zeros((len(r), 41))
        shares = {key: np.zeros(len(g)) for key in role}
        for subset in np.array_split(order, 5):
            hold = train & np.isin(series, subset)
            tr = train & ~hold
            assert not np.intersect1d(series[tr], series[hold]).size
            predict(tr, hold, rates, shares)
            done |= hold
        assert np.array_equal(done, train)
        predict(train, test, rates, shares)
        return rates, shares

    return nested


def build(z, train, test, nested):
    from varisciteview16 import softmax

    r, g, i, n = z["r"], z["g"], z["slot"], z["size"]
    x = z["x"]
    q, shares = nested(train, test)
    beg = n.cumsum() - n
    own = z["who"][g] == i
    hshot = z["screens"].any(1)
    steps = z["cue"][:, 0].any((1, 2))
    guns = z["cue"][:, 1].any((1, 2))
    near = np.c_[x[:, 3], x[:, 5:14], x[:, 24:27], x[:, 30:33], hshot, steps, guns]

    def pool(x):
        return np.add.reduceat(x.astype(float), beg, axis=0) / n[:, None]

    common = np.c_[
        np.ones(len(r)),
        q[:, :4],
        q[:, 24],
        n / 5,
        z["side"],
        x[beg, 4],
        z["history"],
        z["quiet"],
        z["step"],
        z["moving"],
        pool(near),
    ]
    for k, h in enumerate(HORIZONS):
        at = 4 + 4 * k
        wait, direct, trade_direct, take = q[:, at : at + 4].T
        hazard = wait * q[:, 25 + k]
        clean = z["death"] & (z["warning"] >= h)
        responsive = np.c_[
            common, wait, q[:, 25 + k], direct, hazard, wait * q[:, 0], take, q[:, at + 13], z["public"], q[:, at + 28]
        ]
        offset = fit_offset(responsive, direct, clean, train, 12)
        gate = fit_offset(responsive, hazard, clean, train, 12)
        stack = fit_offset(responsive, (direct + hazard) / 2, clean, train, 12)
        # Train role competition only on clean training labels. At test,
        # allocate unconditional mass to every live friendly candidate.
        roles = np.c_[shares[h], shares["any"], shares["sight"], shares["body" + str(h)]]
        motion = np.c_[
            near,
            roles[:, 0] * 4,
            roles[:, 1] * 4,
            roles[:, 2] * 4,
            roles[:, 3] * 4,
            (roles[:, 1] - roles[:, 0]) * wait[g],
            roles[:, 2] * q[g, 2],
            x[:, 13] * steps,
            x[:, 13] * guns,
        ]
        actor_score = np.exp((motion @ softmax(motion, g, own, (train & clean)[g])).clip(-15, 15))
        actor = actor_score / np.bincount(g, actor_score)[g]
        control = np.c_[near, roles[:, 0] * 4, roles[:, 1] * 4]
        score = np.exp((control @ softmax(control, g, own, (train & clean)[g])).clip(-15, 15))
        basic = score / np.bincount(g, score)[g]
        # Estimate which side loses the player, conditional on each possible
        # friendly participant, and whether the killer gets traded.
        condition = np.c_[
            np.ones(len(g)), motion, pool(near)[g], q[g, 0], q[g, 2], q[g, 3], n[g] / 5, x[:, 2], z["public"][g]
        ]
        selected = own & (train & clean)[g]
        evenly = np.full(len(g), 0.5)
        takes = fit_offset(condition, evenly, ~z["give"][g], selected, 20)
        base_trade = fit_offset(condition, q[g, 24], z["traded"][g], selected, 25)
        active = stack[g] * actor
        plans = dict(
            direct=direct[g] * roles[:, 0],
            body=q[g, at + 13] * roles[:, 3],
            split=hazard[g] * roles[:, 0],
            transfer=hazard[g] * roles[:, 1],
            screen=hazard[g] * roles[:, 2],
            public=q[g, at + 28] * roles[:, 0],
            stack=active,
            rate=stack[g] * roles[:, 0],
            role=direct[g] * actor,
            basic=stack[g] * basic,
            gated=gate[g] * actor,
            offset=offset[g] * actor,
        )
        trade = dict(
            direct=trade_direct[g] * shares["trade" + str(h)],
            split=plans["split"] * q[g, 24],
            stack=active * base_trade,
        )
        victim = dict(direct=take[g] * shares["victim" + str(h)], split=plans["split"] * 0.5, stack=active * takes)
        killer = dict(
            direct=q[g, 39 + k] * shares["killer" + str(h)], split=plans["split"] * 0.5, stack=active * (1 - takes)
        )
        np.testing.assert_allclose(victim["stack"] + killer["stack"], active)
        for task, models in [("participant", plans), ("victim", victim), ("trade", trade), ("killer", killer)]:
            for name, p in models.items():
                matrix = np.zeros((len(r), 5))
                matrix[g, i % 5] = p
                assert (matrix.sum(1) <= 1 + 1e-6).all()
                score = matrix.max(1)
                who = 5 * z["side"] + matrix.argmax(1)
                yield (h, task, name), matrix, score, who


def refit(z, fit, split):
    plans = {}
    done = np.zeros(len(z["r"]), bool)
    for train, test in zip(z["train_" + split], z["test_" + split], strict=True):
        assert not done[test].any()
        subsets = [train, train & z["quiet"]]
        for key, mat, top, who in build(z, train, test, fit):
            if key not in plans:
                plans[key] = np.zeros_like(mat), np.zeros_like(top), np.full_like(who, -1), np.zeros((len(mat), 2, 2))
            scores, pred, name, limits = plans[key]
            scores[test] = mat[test]
            pred[test] = top[test]
            name[test] = who[test]
            for field, subset in enumerate(subsets):
                budget = np.unique(z["group"][subset]).size
                for k, fraction in enumerate(BUDGETS):
                    limits[test, field, k] = cutoff(z, top, subset, round(budget * fraction))
        done |= test
    assert done.all()
    print("fitted", split, flush=True)
    return plans


def evaluate(d, z, split, plans, records):
    r = z["r"]
    prior = z["quiet"]
    paired = intervals(z)
    scopes = {"all": r >= 0, "quiet": prior}
    if split == "strict":
        scopes.update(
            crowd=(z["size"] >= 3) & (z["opponents"] >= 2),
            level=z["size"] == z["opponents"],
            before=~z["planted"],
            planted=z["planted"],
        )
    for h in HORIZONS:
        active = z["death"] & (z["warning"] >= h)
        for task, allowed in dict(
            participant=active, victim=active & ~z["give"], killer=active & z["give"], trade=active & z["traded"]
        ).items():
            label = np.zeros((len(r), 5))
            label[allowed, z["who"][allowed] % 5] = 1
            loss = {}
            probs = {}
            names = {a[2]: v for a, v in plans.items() if a[:2] == (h, task)}
            for model, (scores, pred, _who, _limits) in names.items():
                mass = scores.sum(1)
                np.testing.assert_allclose(scores.max(1), pred)
                loss[model] = np.square(scores - label).sum(1) + np.square(mass - allowed)
                probs[model] = np.square(mass - allowed)
            for scope, mask in scopes.items():
                ci = bootstrap(d, r[mask])
                for model, (scores, _pred, who, _limits) in names.items():
                    if scope not in ("all", "quiet") and model not in ("direct", "stack", "public", "split", "body"):
                        continue
                    ref = "direct"
                    records.append(
                        dict(
                            split=split,
                            test="joint",
                            h=h,
                            task=task,
                            scope=scope,
                            model=model,
                            ref=ref,
                            n=mask.sum(),
                            events=allowed[mask].sum(),
                            hits=((who == z["who"]) & allowed & mask).sum(),
                            pred=scores.sum(1)[mask].mean(),
                            obs=allowed[mask].mean(),
                            brier=loss[model][mask].mean(),
                            rate=probs[model][mask].mean(),
                            **ci((loss[ref] - loss[model])[mask]),
                        )
                    )
                if task == "participant" and scope in ("all", "quiet"):
                    for ref in ("public", "basic", "rate", "role", "split"):
                        records.append(
                            dict(
                                split=split,
                                test="compare",
                                h=h,
                                task=task,
                                scope=scope,
                                model="stack",
                                ref=ref,
                                n=mask.sum(),
                                **ci((loss[ref] - loss["stack"])[mask]),
                            )
                        )
            for field, mask in enumerate([r >= 0, prior]):
                scope = ["all", "quiet"][field]
                opportunities = len(np.unique(z["group"][mask]))
                for j, budget in enumerate(BUDGETS):
                    _, raw, base, cuts = names["direct"]
                    prior_ids = choose(z, mask & (raw >= cuts[:, field, j]))
                    previous = prior_ids[allowed[prior_ids] & (base[prior_ids] == z["who"][prior_ids])]
                    for model, (_scores, pred, who, limits) in names.items():
                        if model not in ("stack", "direct", "public", "rate", "split", "body", "basic"):
                            continue
                        ids = choose(z, mask & (pred >= limits[:, field, j]))
                        right = z["who"] == who
                        good = ids[allowed[ids] & right[ids]]
                        failed = ids[~(allowed[ids] & right[ids])]
                        assert len(ids) > 0
                        records.append(
                            dict(
                                split=split,
                                test="call",
                                h=h,
                                task=task,
                                scope=scope,
                                model=model,
                                ref="direct",
                                budget=budget,
                                n=len(ids),
                                events=allowed[ids].sum(),
                                hits=len(good),
                                miss=len(failed),
                                ref_n=len(prior_ids),
                                ref_hits=len(previous),
                                opportunities=opportunities,
                                early=(z["warning"][ids] < h).sum(),
                                wrong=(allowed[ids] & ~right[ids]).sum(),
                                absent=((z["warning"][ids] >= h) & ~z["death"][ids]).sum(),
                                pred=pred[ids].mean(),
                                obs=len(good) / len(ids),
                                brier=np.square(pred[ids] - (allowed[ids] & right[ids])).mean(),
                                warning=np.median(z["warning"][good]) / 64 if len(good) else None,
                                lag=np.median(z["dead"][good]) / 64 if len(good) else None,
                                full=(z["warning"][good] >= 64).sum(),
                                trade=z["traded"][good].sum(),
                                kill=z["give"][good].sum(),
                                won=z["win"][good].sum(),
                                **paired((ids, good), (prior_ids, previous)),
                            )
                        )
                        if (split, h, task, scope, model, budget) == (
                            "strict",
                            32,
                            "participant",
                            "all",
                            "stack",
                            0.10,
                        ):
                            for part in (good[z["traded"][good] & (z["warning"][good] >= 64)], failed):
                                for k in part[np.argsort(-pred[part])[:3]]:
                                    meta = d.iloc[r[k]]
                                    print(
                                        "example",
                                        meta["map"],
                                        meta["round"],
                                        r[k],
                                        z["tick"][k],
                                        pred[k],
                                        "slot",
                                        who[k] + 1,
                                        z["who"][k] + 1,
                                        z["enemy"][k] + 1,
                                        "quiet",
                                        prior[k],
                                        "win",
                                        z["win"][k],
                                        "kill",
                                        z["give"][k],
                                        z["warning"][k],
                                        z["dead"][k],
                                        z["reply"][k],
                                        flush=True,
                                    )


if __name__ == "__main__":
    data = development()[0]
    bank = load()
    outcomes(data, bank)
    train_models = statistics(data, bank)
    rows = []
    for fold in ("strict", "teams", "maps"):
        estimates = refit(bank, train_models, fold)
        evaluate(data, bank, fold, estimates, rows)
    pd.DataFrame(rows).to_csv(OUT / "epidoteview.csv", index=False, float_format="%.8f")
