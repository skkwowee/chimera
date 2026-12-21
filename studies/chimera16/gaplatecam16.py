"""Spectator shot selection 1-2 seconds before the next death, development only.

Clock and strict kill rules match gapfreshcam16. Early second kills and all
other failures count as misses. Compare direct prediction to the product of
surviving the first 63 ticks and a reply by tick 128 given survival. Each
hazard uses only information at the first death. Conditional assignment is
fit on training-fold late kills and scored on every eligible opening tick.
As an alternative, condition the late fraction on candidate actor features
using observed killers in training only. Apply to every survivor at test.

The original probabilities for any second kill are multiplied by the
training late fraction to compare calibration. Their unscaled .20 policy
defines the reference budget and original clocks. Budget comparisons apply
a single cutoff per split and method using held scores only, then take the
earliest crossing per round. These are offline comparisons of ranking.
First05/10/15 use fixed thresholds on prospective late-shooter scores.
Forward100/200 hold alert times fixed to compare only camera assignment.
Gain intervals resample series, with all forecasts and cutoffs fixed.
Scope all reports counts for clocks with opposing survivors and Brier
scores on every clock, including forced abstentions.
Diagnostic lane matches and first gun damage for correct calls are
retrospective only. Gun damage may follow an earlier missed shot.
Forward/backward use gapcorner16 projections of the past quarter-second
of motion, stopping at obstacles. All projected lanes are currently blocked
in both directions. No prediction of smoke, flash, turns or actual paths.
These are spectator features. They do not establish player perception.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapfreshcam16 import inputs
from gaplanehold16 import transfer
from gapopener16 import conditional, logistic
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(d, t, r, e, a, b, role, forms):
    with np.load(OUT / "gapliveview-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        sight = z["possible"][:, -1]
        prior = z["possible"][:, :-1].any(1)
        wall = z["wall"][:, -1]
        step = z["step"].any(1).transpose(0, 2, 1)
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        fired = z["fire"][:, -2:].any(1)
        hp = z["x"][:, -1, :, 5]
    live = hp > 0
    n = len(r)
    available = live[:, :5].any(1) & live[:, 5:].any(1)
    assert np.array_equal(available, np.bincount(e, minlength=n) > 0)
    first = t["first_tick"][r]
    opener = t["killer"][r]
    count = live.sum(1)
    k = np.arange(n)
    hit = forms["fresh"][:, 4] > 0
    same = role == 0
    other = role == 1
    see = sight[e, a, b]
    seen = prior[e, a, b]
    clear = wall[e, a, b]
    hear = step[e, a, b]

    def peak(*values):
        x = np.zeros((n, len(values)))
        np.maximum.at(x, e, np.column_stack(values))
        return x

    common = np.c_[
        count,
        live[:, :5].sum(1),
        first / 64,
        d.seconds.to_numpy()[r],
        opener // 5,
        np.bincount(e, hit, minlength=n),
        peak(hit * same, hit * other, hit * (role == 2)),
    ]
    context = {}
    pairs = {}
    # Pair columns are built by gapfreshcam16.inputs. Keep identifying
    # players, first death and observed damage unchanged in stale controls.
    for key in ("anchor", "stale_aim", "fresh"):
        x = forms[key]
        assert x.shape[1] == 35
        near, closing = x[:, 8], x[:, 10]
        health, speed, aim, fine = x[:, 11], x[:, 17], x[:, 18], x[:, 19]
        reverse = x[:, 30]
        engage = near * aim
        context[key] = np.c_[
            common,
            peak(
                near,
                near * same,
                near * other,
                near * closing,
                aim,
                fine,
                engage,
                engage * same,
                engage * other,
                engage * (role == 2),
                aim * reverse,
                engage * speed,
                engage * (100 - x[:, 23]),
                (100 - health) * same,
            ),
        ]
        pairs[key] = x
    x = forms["fresh"]
    sense = np.c_[see, seen, clear, hear, fired[e, a], fired[e, b], see * x[:, 18], see * x[:, 19]]
    pairs["sense"] = np.c_[x, sense]
    context["sense"] = np.c_[
        context["fresh"],
        peak(see, clear, seen, hear, see * x[:, 18], see * x[:, 19], see * same, see * (role == 2)),
        (fired & live).sum(1),
        fired[k, opener],
        np.bincount(e, see, minlength=n),
    ]
    with np.load(OUT / "gapcorner-local.npz") as z:
        for name, ids in dict(r=r, e=e, a=a, b=b).items():
            np.testing.assert_array_equal(z[name], ids)
        lanes = z["lanes"]
    for key, opening in dict(
        forward=lanes[:, 0],
        backward=lanes[:, 1],
        teammate=lanes[:, 2],
        strafe=lanes[:, 3:].any(1),
    ).items():
        near = opening[:, :2].any((1, 2))
        later = opening[:, 2].any(1) & ~near
        align = x[:, 18]
        pairs[key] = np.c_[pairs["sense"], near, later, align[:, None] * opening.any(1), opening.mean(1)]
        context[key] = np.c_[context["sense"], peak(near, later, near * align, later * align)]
    # Fewer interactions to limit overfitting with only ~300 late kills.
    lane = lanes[:, 0].any((1, 2))
    touch = (x[:, 4] + x[:, 5]) > 0
    pairs["compact"] = np.c_[
        x[:, [0, 1, 2, 8, 10, 11, 15, 17, 18, 23, 30]],
        touch,
        see,
        clear,
        lane,
        lane * x[:, 18],
    ]
    context["compact"] = np.c_[
        count,
        first,
        d.seconds.to_numpy()[r],
        hp[k, opener],
        (fired & live).sum(1),
        peak(touch, x[:, 8], x[:, 18], x[:, 19], x[:, 20], clear, see, see * x[:, 18], lane, lane * x[:, 18]),
    ]
    quiet = ~peak(see, hit).any(1)
    return available, context, pairs, quiet


def predict(d, n, split, r, e, a, target, early, late, available, context, pairs):
    test = (r >= n) == (split == "extra")
    rows = r[test]
    with np.load(OUT / f"gapfreshcam-{split}-local.npz") as z:
        np.testing.assert_array_equal(z["r"], rows)
        fresh = z["fresh"]
    assert np.array_equal(fresh.sum(1) > 0, available[test])
    ratio = np.full(len(r), np.nan)
    const = np.zeros(len(r))
    # Create one row per live candidate shooter with a live opponent.
    ea, actor = np.unique(np.c_[e, a], axis=0).T
    ix = np.searchsorted(10 * ea + actor, 10 * e + a)
    np.testing.assert_array_equal([ea[ix], actor[ix]], [e, a])
    truth = np.bincount(ix, target, minlength=len(ea)) > 0
    np.testing.assert_array_equal(np.bincount(ea, truth, minlength=len(r)), early | late)
    x = pairs["forward"]
    z = np.c_[
        x[:, [0, 1, 4, 5, 8, 15, 17, 18, 19, 30, 31]],
        x[:, 35:],
        x[:, 30] * (100 - x[:, 11]),
        x[:, 18] * (100 - x[:, 23]),
    ]
    actors = np.zeros((len(ea), z.shape[1]))
    np.maximum.at(actors, ix, z)
    actors = np.c_[actors, context["forward"][ea]]
    timing = np.zeros((len(r), 10))
    masses = {key: np.zeros(len(r)) for key in [*context, "direct", "shrink"]}
    score = {key: np.full(len(e), np.nan) for key in pairs}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train = np.isin(r, tr) & available
        check = np.isin(r, te)
        if not check.any():
            continue
        assert np.isnan(ratio[check]).all()
        ratio[check] = late[train].sum() / (late | early)[train].sum()
        check &= available
        if not check.any():
            continue
        const[check] = late[train].mean()
        fit, score_at = train[ea] & truth, check[ea]
        timing[ea[score_at], actor[score_at]] = logistic(actors, late[ea], fit, score_at)
        for key, x in context.items():
            early_prob = logistic(x, early, train, check)
            after = logistic(x, late, train & ~early, check)
            masses[key][check] = (1 - early_prob) * after
            score[key][check[e]] = conditional(pairs[key], target, e, (train & late)[e], check[e])
        masses["direct"][check] = logistic(context["fresh"], late, train, check)

        # Keep the forward shooter assignment, shrink the hazard logits
        # more aggressively than the default C=0.03.
        def shrink(label, select, check=check):
            x = context["forward"]
            sc = StandardScaler().fit(x[select])
            model = LogisticRegression(C=0.003, max_iter=300).fit(sc.transform(x[select]), label[select])
            assert model.n_iter_.max() < 300
            return model.predict_proba(sc.transform(x[check]))[:, 1]

        masses["shrink"][check] = (1 - shrink(early, train)) * shrink(late, train & ~early)
    assert np.array_equal(np.isfinite(ratio), test)
    share = fresh / fresh.sum(1, keepdims=True).clip(min=1e-12)
    probs = dict(
        original=fresh * ratio[test, None],
        constant=share * const[test, None],
        retime=share * masses["fresh"][test, None],
        retime_forward=share * masses["forward"][test, None],
        actor_time=fresh * timing[test],
    )
    for key in pairs:
        sel = test[e]
        assert np.array_equal(np.isfinite(score[key]), sel)
        p = np.zeros((len(r), 10))
        np.add.at(p, (e[sel], a[sel]), score[key][sel])
        np.testing.assert_allclose(p[test].sum(1), available[test], atol=1e-7)
        probs[key] = p[test] * masses[key][test, None]
        if key == "fresh":
            probs["direct"] = p[test] * masses["direct"][test, None]
        if key == "forward":
            probs["shrink"] = p[test] * masses["shrink"][test, None]
    assert all((p >= 0).all() and (p.sum(1) <= 1 + 1e-8).all() for p in probs.values())
    return fresh, probs


def budget(rd, clock, score, limit):
    # Set a single score cutoff. No choice between clocks based on the
    # subsequent events. Earliest crossing of the cutoff still wins.
    peak = np.zeros(rd.max() + 1)
    np.maximum.at(peak, rd, score)
    cutoff = np.partition(peak, -limit)[-limit]
    assert cutoff > 0
    picked = choose(rd, clock, score >= cutoff)
    assert len(picked) == limit
    return picked


def evaluate(d, t, rows, split, raw, probs, quiet):
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[rows]
    clock = d.seconds.to_numpy()[rows] + t["first_tick"][rows] / 64
    base = choose(rd, clock, raw.max(1) >= 0.2)
    eligible = raw.sum(1) > 0
    lag = t["second_tick"][rows] - t["first_tick"][rows]
    late = lag >= 64
    shooter = t["second_killer"][rows]
    early = (lag > 0) & ~late
    np.testing.assert_array_equal(early | late, shooter >= 0)
    assert (lag[late] <= 128).all()
    truth = np.eye(11)[np.where(late, shooter + 1, 0)]
    loss = {k: ((np.c_[1 - p.sum(1), p] - truth) ** 2).sum(1) for k, p in probs.items()}
    g = pd.factorize(d.series.iloc[rows])[0]
    m = g.max() + 1
    w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    count = w @ np.bincount(g)
    records = []
    intervals = {}
    forward = probs["forward"].max(1)
    with np.load(OUT / "gapcorner-local.npz") as z:
        lanes = z["lanes"][:, :2].any((2, 3))
        path = np.zeros((len(z["r"]), 10, 10, 2), bool)
        path[z["e"], z["a"], z["b"]] = lanes
        where = np.searchsorted(z["r"], rows)
        np.testing.assert_array_equal(z["r"][where], rows)
        path = path[where]
    gun = t["gun_tick"][rows] - t["first_tick"][rows]
    for key, p in probs.items():
        pick = p.argmax(1)
        right = (pick == shooter) & eligible
        top = p.max(1)
        # Reference budget uses original unscaled ordering. Display the
        # estimated late confidence, even for the original camera.
        rank = raw.max(1) if key == "original" else top
        options = dict(
            all=np.flatnonzero(eligible),
            original20=base,
            matched=budget(rd, clock, rank, len(base)),
            best100=budget(rd, clock, rank, 100),
            best200=budget(rd, clock, rank, 200),
            forward100=budget(rd, clock, forward, 100),
            forward200=budget(rd, clock, forward, 200),
            first05=choose(rd, clock, top >= 0.05),
            first10=choose(rd, clock, top >= 0.10),
            first15=choose(rd, clock, top >= 0.15),
        )
        if key == "original":
            np.testing.assert_array_equal(options["matched"], base)
        for scope, ix in options.items():
            if not len(ix):
                continue
            good = ix[right[ix] & late[ix]]
            possible = ix[late[ix]]
            roles = np.bincount(t["reply"][rows[good]], minlength=5)
            projected = path[good, pick[good], t["second_victim"][rows[good]]]
            rec = dict(
                split=split,
                scope=scope,
                model=key,
                calls=len(ix),
                late=len(possible),
                hits=len(good),
                wrong_late=len(possible) - len(good),
                early=early[ix].sum(),
                right_early=(right[ix] & early[ix]).sum(),
                none=(shooter[ix] < 0).sum(),
                victim_late=(pick[possible] == t["second_victim"][rows[possible]]).sum(),
                precision=len(good) / len(ix),
                forecast=top[ix].mean(),
                conditional=len(good) / max(len(possible), 1),
                median_s=np.median(lag[good]) / 64 if len(good) else None,
                double=roles[1],
                ally=roles[2],
                trade=roles[3],
                other=roles[4],
                picks_opener=(pick[ix] == t["killer"][rows[ix]]).sum(),
                quiet=quiet[ix].sum(),
                quiet_hits=quiet[good].sum(),
                opener_alone=(t["killer"][rows[possible]] == shooter[possible]).sum(),
                coverage=len(good) / late.sum(),
                forward_calls=path[ix, pick[ix], :, 0].any(1).sum(),
                forward_hits=projected[:, 0].sum(),
                reverse_hits=projected[:, 1].sum(),
                gun_after=(gun[good] > 0).sum(),
                gun_after_1s=(gun[good] >= 64).sum(),
            )
            if scope in ("matched", "best100", "best200", "original20", "forward100", "forward200"):
                samples = (w @ np.bincount(g[good], minlength=m)) / (w @ np.bincount(g[ix], minlength=m))
                if key == "original":
                    intervals[scope] = samples
                delta = samples - intervals[scope]
                rec["gain_low"], rec["gain_high"] = np.quantile(delta, [0.025, 0.975])
            if scope == "all":
                rec["brier_all"] = loss[key].mean()
                for ctrl in ("original", "constant", "retime", "stale_aim", "backward", "sense"):
                    by = np.bincount(g, loss[ctrl] - loss[key])
                    lo, hi = np.quantile((w @ by) / count, [0.025, 0.975])
                    rec.update({ctrl + "_gain": by.sum() / len(rows), ctrl + "_low": lo, ctrl + "_high": hi})
            records.append(rec)
    return records


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, e, a, b, role, target, forms = inputs(h, t)
    available, context, pairs, quiet = design(d, t, r, e, a, b, role, forms)
    lag = t["second_tick"][r] - t["first_tick"][r]
    early = (lag > 0) & (lag < 64)
    late = lag >= 64
    records = []
    for split in ("maps", "teams", "extra"):
        test = (r >= n) == (split == "extra")
        rows = r[test]
        raw, probs = predict(d, n, split, r, e, a, target, early, late, available, context, pairs)
        np.savez_compressed(
            OUT / f"gaplatecam-{split}-local.npz",
            r=rows,
            first_tick=t["first_tick"][rows],
            raw=raw,
            quiet=quiet[test],
            **probs,
        )
        records.extend(evaluate(d, t, rows, split, raw, probs, quiet[test]))
        print(split, flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "gaplatecam.csv", index=False)
    print(frame.query("scope=='matched'").iloc[:, :21].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
