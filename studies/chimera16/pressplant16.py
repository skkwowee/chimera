"""When and where does the C4 arrive? Development spectator experiment.

All preplant development snapshots, including those without a current
holder. The site with more current route-weighted T presence is first.
Labels are no future plant or one of two sites crossed with (0,8],
(8,20], (20,end] seconds. Future planter XYZ selects the nearer static
radar site for scoring only. Saturate deadlines at 115 seconds.

Fit plant-by-20, earlier conditional on by-20, later conditional on
no plant by 20, and site conditional on event time. Estimate T win
directly or condition on actual branches in training and marginalize
over all predicted branches at test. The held observation never selects
a branch. Same full state features for the direct and integrated fits.
Prior carrier coordinates proxy stale information, not a ground C4 fix.
Sight and step opportunity are estimates, not player knowledge.
Shared clock and map/team exclusions as fuserisk16. One weight per
snapshot, paired series resampling with fixed fits. All exploratory.
An alert selects the first held probability >=.60 for one particular
site within 20 seconds, outside a reported carrier bomb zone. No site
guess counts as correct unless a timely plant occurs. No future labels
are used for alert selection. The carrier-only comparison also uses
current T presence to order its two sites, but receives no site counts.
For stale cases (last recorded carrier within 8 seconds) compare age
alone and reversing only the stale coordinates. No inference is made
about actual sitting C4 positions. The receiver controls rotate whole
exposure/shot flags across current living teammates.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapdouble16 import setup
from gapradar16 import sites
from gapsitegrid16 import routes
from gapvoice16 import steps
from history16 import DEST, OUT, development, load_forecasts
from pairpaths16 import graph
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def targets_and_last(d, h, r, inv):
    """Separate label-only planter from current and last carrier proxy."""
    frame = d.iloc[r].reset_index(drop=True)
    event = np.zeros((len(r), 4))
    for (s, key), ix in frame.groupby(["series", "demo"]).indices.items():
        t = np.load(DEST / "clock_local" / f"{s}_{key}.npy")
        event[ix] = t[frame["round"].to_numpy()[ix] - 1]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    future = np.isfinite(delay)
    np.testing.assert_allclose(event[future, 0] / 64 - frame.seconds.to_numpy()[future], delay[future])
    assert np.isfinite(event[future]).all()
    last = np.where(inv.any(2), np.arange(inv.shape[1]), -1).max(1)
    row = np.arange(len(r))
    slot = inv[row, last].argmax(1)
    prior = h[r, last, slot, :3]
    known = last >= 0
    proxy = np.zeros((len(r), 2))
    distance = np.full_like(proxy, np.inf)
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    for m, ix in frame.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        cases = ix[future[ix]]
        old = ix[known[ix]]
        for k, nodes in enumerate(sites(m, tree.data, meta["de_" + m])):
            distance[cases, k] = tree.__class__(tree.data[nodes]).query(event[cases, 1:])[0]
            proxy[old, k] = routes(tree, adj, nodes, prior[old])[0][:, 0]
        if m == "nuke":
            low = event[cases, 3] < meta["de_nuke"]["lower_level_max_units"]
            np.testing.assert_array_equal(low, distance[cases].argmin(1))
    assert (distance[future].min(1) < 650).all()
    return delay, distance.argmin(1), proxy, known, (inv.shape[1] - 1 - last) * 0.5


def access(h, r, live):
    with np.load(OUT / "pastview-local.npz") as q:
        possible = q["possible"][r, -5:]
    with np.load(OUT / "demosound-local.npz") as q:
        msg = q["events"][r, -4:, :, 1]
        heard = np.zeros((len(r), 10, 10), bool)
        for a in range(0, len(r), 2048):
            ix = slice(a, a + 2048)
            heard[ix] = (steps(h, r[ix], msg[ix]) > 0).any(1)
        audio = q["available"][r]
    contact = (possible.any(1) | heard.swapaxes(1, 2)) & live[:, None, :] & live[:, :, None]
    exposed = contact.any(1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r].any(1) & live
    return exposed, fire, audio


def inputs(d, h):
    r = np.flatnonzero(~h[:, -1, :, 13].any(1))
    x = h[r, -1]
    n = len(r)
    i = np.arange(n)
    with np.load(OUT / "pressgrid-local.npz") as z:
        live = z["live"][r]
        dist = z["dist"][r, ..., 0]
        carrier = z["carrier"][r].astype(bool)
        np.testing.assert_array_equal(z["ages"], [128, 64, 0])
    np.testing.assert_array_equal(live, x[:, :, 5] > 0)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, :, :, 0].astype(bool)
    np.testing.assert_array_equal(carrier, inv[:, -1])
    assert not (carrier & ~live).any() and not carrier[:, 5:].any() and (carrier.sum(1) <= 1).all()
    delay, site, proxy, known, age = targets_and_last(d, h, r, inv)
    now = dist[:, :, -1]
    reach = np.exp(-now / 1200) * live[:, None]
    focus = reach[:, :, :5].sum(2).argmax(1)
    order = np.c_[focus, 1 - focus]
    reach = reach[i[:, None], order]
    side = reach[:, :, :5].sum(2)
    guard = reach[:, :, 5:].sum(2)
    held = carrier.any(1)
    current = carrier.argmax(1)
    np.testing.assert_allclose(proxy[held], now[i[held], :, current[held]], atol=0.01)
    proxy = proxy[i[:, None], order]
    inside = (carrier & np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1].astype(bool)).any(1)
    clock = d.seconds.to_numpy()[r]
    left = 115 - clock
    assert (left > 0).all() and (delay > 0).all()
    assert (delay[np.isfinite(delay)] <= left[np.isfinite(delay)]).all()
    # 0 none, 1/2 fast, 3/4 middle, 5/6 late, odd labels point to T-heavy site.
    period = np.select([delay <= 8, delay <= 20, np.isfinite(delay)], [1, 2, 3], default=0)
    y = np.where(period > 0, period * 2 - 1 + (site != focus), 0)
    t, ct = live.reshape(n, 2, 5).sum(2).T

    def diff(k):
        val = x[:, :, k] * live
        return val[:, :5].sum(1) - val[:, 5:].sum(1)

    roster = np.c_[
        clock,
        (clock - 70).clip(min=0),
        (clock - 95).clip(min=0),
        t,
        ct,
        (t - ct) / (t + ct),
        t == 1,
        ct == 1,
        diff(5),
        diff(6),
        diff(7),
    ]
    move = ((dist[:, :, 0] - now) / 500).clip(-1, 1)[i[:, None], order] * live[:, None]
    runs = (move[:, :, :5] * reach[:, :, :5]).sum(2)
    shift = (move[:, :, 5:] * reach[:, :, 5:]).sum(2)
    exposed, fire, audio = access(h, r, live)
    zone = inside[:, None] * np.exp(-proxy / 700)

    def status(available, location):
        return np.c_[
            held,
            inside,
            available,
            np.where(available, age, 0),
            np.exp(-location / 700) * available[:, None],
            np.log1p(location / 700) * available[:, None],
            (move * carrier[:, None]).sum(2),
            zone,
        ]

    def pressure(flip=False):
        defend = guard[:, ::-1] if flip else guard
        return np.c_[
            side, defend, (side[:, 0] - defend[:, 0]) * np.exp(-left / 30), runs, shift[:, ::-1] if flip else shift
        ]

    def signals(who):
        return np.c_[(reach[:, :, :5] * who[:, None, :5]).sum(2), (reach[:, :, 5:] * who[:, None, 5:]).sum(2)]

    cues = np.c_[signals(exposed), signals(fire), audio, (carrier & exposed).any(1)]
    current_x = status(held, proxy)
    last_x = status(known, proxy)
    wrong_x = status(known, np.where(held[:, None], proxy, proxy[:, ::-1]))
    peer = peer_index(live)
    observed = exposed[i[:, None], peer]
    shot = fire[i[:, None], peer]
    wrong_cues = np.c_[signals(observed), signals(shot), audio, (carrier & observed).any(1)]
    features = dict(
        formation=np.c_[roster, pressure()],
        carrier=np.c_[roster, current_x],
        both=np.c_[roster, pressure(), current_x],
        recency=np.c_[roster, pressure(), current_x, known, np.where(known, age, 0)],
        reversed=np.c_[roster, pressure(), wrong_x],
        memory=np.c_[roster, pressure(), last_x],
        full=np.c_[roster, pressure(), last_x, cues],
        peer=np.c_[roster, pressure(), last_x, wrong_cues],
        misaligned=np.c_[roster, pressure(True), last_x, cues],
    )
    assert all(np.isfinite(a).all() for a in features.values())
    return dict(
        r=r,
        won=d.win.to_numpy(int)[r],
        left=left,
        y=y,
        period=period,
        held=held,
        stale=known & ~held,
        inside=inside,
        near=proxy.argmin(1),
        delay=delay,
    ), features


def logit(x, y, penalty=0.03):
    fit = LogisticRegression(C=penalty, solver="newton-cholesky", max_iter=50, tol=1e-5).fit(x, y)
    assert fit.n_iter_[0] < 50
    return fit


def branch(X, Z, period, y, left):
    plant = period > 0
    soon = (period == 1) | (period == 2)

    def prob(mask, target):
        return logit(X[mask], target[mask]).predict_proba(Z)[:, 1]

    within = prob(np.ones(len(y), bool), soon)
    fast = np.where(left <= 8, 1, prob(soon, period == 1))
    later = np.where(left <= 20, 0, prob(~soon, period == 3))
    probabilities = np.c_[(1 - within) * (1 - later), within * fast, within * (1 - fast), (1 - within) * later]
    timing = np.eye(3)
    site = logit(np.c_[X[plant], timing[period[plant] - 1]], (y[plant] % 2) == 1)
    first = expit((Z @ site.coef_[0, :-3] + site.intercept_[0])[:, None] + site.coef_[0, -3:])
    out = np.stack([first, 1 - first], 2) * probabilities[:, 1:, None]
    return np.c_[probabilities[:, 0], out.reshape(len(Z), 6)]


def estimate(d, n, data, features, split):
    r, y, period, left, won = [data[key] for key in ("r", "y", "period", "left", "won")]
    test = (r >= n) == (split == "extra")
    ix = np.flatnonzero(test)
    branch_p = {m: np.full((len(r), 7), np.nan) for m in features}
    wins = {}
    labels = np.arange(7)
    options = {
        "by20": np.isin(labels, [1, 2, 3, 4])[:, None] * 3,
        "ever": (labels > 0)[:, None] * 3,
        "time": np.eye(4)[(labels + 1) // 2] * 3,
        "site_time": np.c_[np.eye(4)[(labels + 1) // 2] * 3, np.eye(7) * 1.5],
    }

    def store(key, b, p):
        z = wins.setdefault(key, np.full(len(r), np.nan))
        assert np.isnan(z[b]).all()
        z[b] = p

    for a, b in sets(d, n, r, split):
        for name, x in features.items():
            sc = StandardScaler().fit(x[a])
            X, Z = sc.transform(x[a]), sc.transform(x[b])
            p = branch(X, Z, period[a], y[a], left[b])
            assert np.isnan(branch_p[name][b]).all()
            branch_p[name][b] = p
            if name in ("formation", "both", "full"):
                store("direct_" + name, b, logit(X, won[a]).predict_proba(Z)[:, 1])
            if name != "full":
                continue
            store("direct_ridge", b, logit(X, won[a], 0.003).predict_proba(Z)[:, 1])
            # Different slopes when a plant does occur. Series in the test
            # split only receive integrated values, never branch selections.
            soon = (period[a] > 0) & (period[a] < 3)
            eventual = period[a] > 0
            # Direct competing risks: predict disjoint resolution types
            # jointly, then sum T-win probabilities without winner inputs.
            for key, kind in (("resolution", eventual * 1), ("timed_resolution", soon + 2 * (period[a] == 3))):
                cls = 2 * kind + won[a]
                model = logit(X, cls)
                store(key, b, model.predict_proba(Z)[:, model.classes_ % 2 == 1].sum(1))
            cls = 2 * period[a] + won[a]
            score = np.column_stack([logit(X, cls == q).predict_proba(Z)[:, 1] for q in range(8)])
            store("one_vs_rest", b, score[:, 1::2].sum(1) / score.sum(1))
            for label, mask, prob in (("split20", soon, p[:, 1:5].sum(1)), ("split_ever", eventual, 1 - p[:, 0])):
                value = [logit(X[mask == u], won[a][mask == u]).predict_proba(Z)[:, 1] for u in (0, 1)]
                store(label, b, value[0] * (1 - prob) + value[1] * prob)
            by_period = np.c_[p[:, 0], p[:, 1:].reshape(len(p), 3, 2).sum(2)]
            conditional = np.column_stack(
                [logit(X[period[a] == u], won[a][period[a] == u], 0.003).predict_proba(Z)[:, 1] for u in range(4)]
            )
            store("separate", b, (conditional * by_period).sum(1))
            # For a plant, ask which site's *current* pressure belongs to it.
            # There is no use of post-plant player poses or actual future C4
            # coordinates in held features. For no plant use zero interactions.
            stage = options["site_time"]

            def context(W):
                # Standardized player counts, imbalance, health, equipment
                # and each team's relative density across the two sites.
                links = np.c_[W[:, 3] - W[:, 4], W[:, 5], W[:, 8], W[:, 10]]
                local = np.c_[W[:, 11] - W[:, 12], W[:, 13] - W[:, 14]]
                return links, local

            place = np.where(labels % 2 == 1, 1, -1) * (labels > 0)
            links, local = context(X)
            train = np.c_[X, stage[y[a]], links * eventual[:, None] * 0.25, local * place[y[a], None] * 0.25]
            learner = logit(train, won[a])
            links, local = context(Z)
            terms = learner.coef_[0]
            k = Z.shape[1]
            core = (Z @ terms[:k] + learner.intercept_[0])[:, None]
            offset = stage @ terms[k : k + stage.shape[1]]
            planted = (links @ terms[-6:-2])[:, None] * (labels > 0) * 0.25
            aligned = (local @ terms[-2:])[:, None] * place * 0.25
            value = expit(core + offset + planted + aligned)
            store("interaction", b, (p * value).sum(1))
            store("wrong_interaction", b, (p * expit(core + offset + planted - aligned)).sum(1))
            for key, opt in options.items():
                fit = logit(np.c_[X, opt[y[a]]], won[a])
                k = X.shape[1]
                z = (Z @ fit.coef_[0, :k] + fit.intercept_[0])[:, None]
                value = expit(z + opt @ fit.coef_[0, k:])
                store(key, b, (p * value).sum(1))
                if key == "site_time":
                    store("swap_site", b, (p[:, [0, 2, 1, 4, 3, 6, 5]] * value).sum(1))
    for z in (*branch_p.values(), *wins.values()):
        np.testing.assert_array_equal(np.isfinite(z.reshape(len(r), -1)).all(1), test)
    for z in branch_p.values():
        np.testing.assert_allclose(z[ix].sum(1), 1)
    return ix, {key: p[ix] for key, p in branch_p.items()}, {key: p[ix] for key, p in wins.items()}


def evaluate(d, split, z, index, ps, wins):
    r, y, won, held, near, inside, stale, period = [
        z[key][index] for key in ("r", "y", "won", "held", "near", "inside", "stale", "period")
    ]
    rows = []
    by20 = (period == 1) | (period == 2)
    labels = dict(
        joint=np.eye(7)[y],
        plant20=by20,
        plant8=period == 1,
        ever=period > 0,
        site20=np.eye(3)[np.where(by20, 1 + (y % 2 == 0), 0)],
    )
    forecasts = {
        key: dict(
            joint=p,
            plant20=p[:, 1:5].sum(1),
            plant8=p[:, 1:3].sum(1),
            ever=1 - p[:, 0],
            site20=np.c_[1 - p[:, 1:5].sum(1), p[:, 1] + p[:, 3], p[:, 2] + p[:, 4]],
        )
        for key, p in ps.items()
    }
    for scope, m in (
        ("all", r >= 0),
        ("held", held),
        ("stale", stale),
        ("absent", ~held & ~stale),
        ("outside", ~inside),
    ):
        if m.sum() < 20:
            continue
        diff = setup(d, r[m])

        def record(task, model, ref, truth, p, q, m=m, diff=diff, scope=scope):
            a, b = p[m], truth[m]
            loss = ((a - b) ** 2).reshape(len(b), -1).sum(1)
            alt = ((q[m] - b) ** 2).reshape(len(b), -1).sum(1)
            vals = {}
            if a.ndim == 1:
                vals.update(observed=b.mean(), predicted=a.mean())
            if task == "site20":
                sub = by20[m]
                loc = a[sub, 1:].argmax(1)
                vals.update(
                    plants=sub.sum(),
                    correct=(loc == b[sub, 1:].argmax(1)).sum(),
                    near_eligible=(held[m][sub] | stale[m][sub]).sum(),
                    near_correct=((near[m][sub] == b[sub, 1:].argmax(1)) & (held[m][sub] | stale[m][sub])).sum(),
                    heavy_correct=b[sub, 1].sum(),
                )
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=task,
                    model=model,
                    ref=ref,
                    n=m.sum(),
                    brier=loss.mean(),
                    **diff(alt - loss),
                    **vals,
                )
            )

        for task, truth in labels.items():
            if scope != "all" and task not in ("plant20", "site20"):
                continue
            for name, f in forecasts.items():
                refs = {
                    "full": ["both", "memory", "misaligned", "peer"],
                    "memory": ["both", "recency", "reversed"],
                }.get(name, ["both"])
                for ref in refs:
                    record(task, name, ref, truth, f[task], forecasts[ref][task])
        for name, p in wins.items():
            refs = ["direct_full"]
            if name == "site_time":
                refs.extend(["time", "ever", "swap_site"])
            if name == "interaction":
                refs.extend(["site_time", "wrong_interaction", "direct_formation", "direct_ridge"])
            if name == "separate":
                refs.extend(["time", "direct_ridge"])
            if name in ("resolution", "timed_resolution", "one_vs_rest"):
                refs.extend(["direct_ridge", "direct_formation"])
            for ref in refs:
                record("win", name, ref, won, p, wins[ref])
    groups = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    for name in ("formation", "both", "memory", "full"):
        candidate = forecasts[name]["site20"][:, 1:]
        score = candidate.max(1)
        ids = np.flatnonzero((score >= 0.6) & ~inside)
        ids = ids[np.argsort(clock[ids])]
        first = ids[np.unique(groups[ids], return_index=True)[1]]
        hit = by20[first] & (candidate[first].argmax(1) == (y[first] % 2 == 0))
        future = z["delay"][index[first]]
        later = (future > 20) & np.isfinite(future)
        no_plant = ~np.isfinite(future)
        correct = first[hit]
        delay = z["delay"][index[correct]]
        rows.append(
            dict(
                split=split,
                scope="outside",
                task="alert20",
                model=name,
                ref="none",
                n=len(first),
                correct=hit.sum(),
                plants=by20[first].sum(),
                predicted=score[first].mean(),
                observed=hit.mean(),
                at_least_five=(delay >= 5).sum(),
                median_lead=np.median(delay),
                rounds=np.unique(groups[~inside]).size,
                no_holder=(~held[first]).sum(),
                late_plants=later.sum(),
                wrong_site=(by20[first] & ~hit).sum(),
                t_no_plant=won[first][no_plant].sum(),
                ct_no_plant=(1 - won[first][no_plant]).sum(),
            )
        )
    return rows


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    data, features = inputs(d, h)
    print("preplant", len(data["r"]), np.bincount(data["y"]), flush=True)
    rows = []
    for split in ("maps", "teams", "extra"):
        index, ps, wins = estimate(d, n, data, features, split)
        rows.extend(evaluate(d, split, data, index, ps, wins))
        print(split, len(index), flush=True)
    out = pd.DataFrame(rows)
    out.round(8).to_csv(OUT / "pressplant.csv", index=False)
    print(
        out.query(
            "scope=='all' and task=='win' and ref=='direct_full' and model in ('direct_full','site_time','interaction')"
        )[["split", "model", "n", "brier", "gain", "low", "high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
