"""Anglesite. Reconsider the first Orpiment alert two seconds later.

Development only. All Orpiment impact wounds on CTs. Recheck an active
unplanted round at +128 ticks regardless of intervening deaths. Keep the
original 20s plant deadline, sites and three-class score. Fit identical
Orpiment logistic heads for plant occurrence, conditional site and CT win.
Frozen uses impact fits trained on all impact rows. Stale refits those
inputs on still-open cases. Feed adds public numbers and losses. Reply
adds who fired, died or killed, friendly HP lost, first CT gun shot
times and public trades. Move adds friendly site approach. Fresh adds 30 degree
half-second anonymous step and gun sectors on survivors. Wrong transfers
the new sectors to the next living listener. Prior replaces the new
sectors with those at impact (restricted to current survivors).
Swap exchanges reply bundles between CTs alive at impact, preserving
public counts and team totals. Blend uses Feed for overall plant probability
and Fresh for destination. Chain adds a common plant log-odds shift to
the Feed CT win fit using only the training outcomes, then averages its
two branches using Fresh's forecast of any plant. Chain_feed weights the
same branches by Feed instead. Both are scored against direct win models.
No_death scores the same fits only where nobody died by the refresh.
Primary strict fresh vs stale on three-way Brier. Other comparisons are
exploratory. Strict excludes both teams, event and map. Teams allows
same map, Maps excludes only map. Series bootstrap fixes predictions.

No damage dealt, enemy identity beyond public kill feed or enemy positions
enter features. Anonymous cue renderer uses interpolated poses through
decision as in Orpiment. No new sight estimates after injury. Reply fire
might be unrelated. Counter is the initially wounded CT killing any T
within 2 seconds. Trade is a CT killing the T who killed another CT after
impact, within 96 ticks, both by refresh. Replay estimates cannot show
perception, communication or causality. No live advice.

All and first per round score every eligible refresh or first eligible
refresh. Alerts use the first 40% impact crossing in the entire round
(highest probability, then earlier row breaks ties), never a replacement
if closed. Each policy reconsiders just that original named site.
An avoided miss was already issued, so this measures timely retractions.
Every settled and remaining case counts. Lead and five are measured from
refresh on retained hits. Anchor loss refers to the CT originally closest
to that site dying by impact +4s. Future loss counts only after refresh.
Shift is Orpiment's friendly reserve transfer at +4s. All three are
descriptive outcomes on the full denominator, including earlier round
ends or plants. Peak calibration uses the most probable site per refresh.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from gapfresh16 import rotate
from history16 import OUT
from irokocue16 import logistic
from orpimentview16 import arcs, data, folds, load, norm, signals
from radargrid16 import graph, routes, sites
from rotateroute16 import bootstrap
from scipy.special import expit

AGE = 128


def replies(raw, q):
    r, t = q["r"], q["tick"]
    n = len(r)
    notice = raw[(raw[:, 5] == 1) | ((raw[:, 5] == 2) & (raw[:, 2] >= 5) & (raw[:, 4] == 1))]
    keys = notice[:, 0] * 10**7 + notice[:, 1]
    assert np.all(np.diff(keys) >= 0)
    mark = r * 10**7 + t
    lo, hi = np.searchsorted(keys, [mark + 1, mark + AGE + 1])
    ct = hi - lo
    i = np.repeat(np.arange(n), ct)
    idx = np.arange(len(i)) + (lo + ct - ct.cumsum())[i]
    _, tick, src, dst, _, kind, _ = notice[idx].T.astype(int)
    lag = tick - t[i]
    assert ((lag > 0) & (lag <= AGE)).all()
    fire = kind == 2
    kill = (kind == 1) & (src >= 5) & (dst >= 0) & (dst < 5)
    loss = (kind == 1) & (src >= 0) & (src < 5) & (dst >= 5)
    shot = np.full((n, 5), AGE + 1)
    np.minimum.at(shot, (i[fire], src[fire] - 5), lag[fire])
    picked = np.full_like(shot, AGE + 1)
    np.minimum.at(picked, (i[kill], src[kill] - 5), lag[kill])
    trades = np.zeros_like(shot, bool)
    # Only credit a strictly earlier loss against another CT.
    iv = np.flatnonzero(loss)
    for e in np.flatnonzero(kill):
        a, b = np.searchsorted(i[iv], [i[e], i[e] + 1])
        z = iv[a:b]
        dt = lag[e] - lag[z]
        if np.any((src[z] == dst[e]) & (src[e] != dst[z]) & (dt > 0) & (dt <= 96)):
            trades[i[e], src[e] - 5] = True
    return shot, picked, trades


def geometry(d, b, raw, q, live, x):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    m = d.iloc[q["r"]]
    n = len(m)
    dist = np.zeros((n, 2, 2, 5))
    row = np.arange(n)[:, None]
    peer = rotate(np.c_[live, live])[:, :5]
    fresh = signals(b, raw, dict(q, valid=live), AGE, x[:, 1, :, 3])
    old = signals(b, raw, dict(q, valid=live), 0, x[:, 0, :, 3])
    on, yaw = fresh
    wrong = (on[row, peer] & live[:, :, None], yaw[row, peer])
    np.testing.assert_array_equal(wrong[0].sum(1), on.sum(1))
    versions = dict(fresh=fresh, wrong=wrong, prior=old)
    score = {k: np.zeros((n, 2, 2, 5)) for k in versions}
    for name, ix in m.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        nodes = tree.data[np.unique(np.floor(tree.data / [180, 180, 120]), axis=0, return_index=True)[1]]
        values = []
        for j, g in enumerate(sites(name, tree.data, meta["de_" + name])):
            dist[ix, j] = routes(tree, adj, g, x[ix, :, :, :3])[0][..., 0]
            values.append(np.exp(-routes(tree, adj, g, nodes)[0][:, 0] / 700))
        for step in range(0, len(ix), 64):
            ii = ix[step : step + 64]
            for k, (heard, theta) in versions.items():
                score[k][ii] = arcs(
                    nodes, np.stack(values, 1), x[ii, 0 if k == "prior" else 1, :, :3], heard[ii], theta[ii]
                )
    return dist, score, versions


def baseline(x):
    x = x.reshape(-1, 2, 118)
    static = x[:, 0, np.r_[1:18, 76:82]]
    side = x[:, :, np.r_[18:27, 36:48, 60:68, 82:90, 98:108]]
    return static, side


def features(ds, q, base):
    d, _, b, raw, fall = ds
    r, t = q["r"], q["tick"]
    i = np.arange(len(r))
    v = q["v"] - 5
    at = t + AGE
    x = b["x"][q["ids"][:, None], np.searchsorted(b["off"], [0, AGE]), 5:].astype(float)
    live = fall[r, 5:] > at[:, None]
    np.testing.assert_array_equal(live, x[:, 1, :, 5] > 0)
    assert live.any(1).all()
    prev = q["valid"]
    ally = prev & (np.arange(5) != v[:, None])
    ct = live.sum(1)
    nt = (fall[r, :5] > at[:, None]).sum(1)
    lost = prev & ~live
    gain = (fall[r, :5] > t[:, None]).sum(1) - nt
    shots, picks, trades = replies(raw, q)
    kill = picks <= AGE
    fire = shots <= AGE
    assert not ((fire | kill) & ~prev).any()
    counter = kill[i, v]
    dist, score, versions = geometry(d, b, raw, q, live, x)
    initial = np.exp(-dist[:, :, 0] / 800)
    current = np.exp(-dist[:, :, 1] / 800)
    state, side = base

    def spatial(*xs):
        return np.stack([(initial * z[:, None]).sum(2) for z in xs], 2)

    forms = {"stale": base}
    public = np.c_[state, ct, nt, ct - nt, nt == 1, ct == 1, lost.sum(1), gain]
    forms["feed"] = (public, side)
    hp = (x[:, 0, :, 5] - x[:, 1, :, 5] * live) * prev / 100
    quick = (AGE + 1 - shots) / AGE
    reply = np.c_[
        public,
        lost[i, v],
        counter,
        fire[i, v],
        quick[i, v],
        (quick * ally).max(1),
        (fire & ally).sum(1),
        (kill & live).sum(1),
        trades.any(1),
        hp.sum(1),
        hp[i, v],
    ]
    fight = np.concatenate([side, spatial(lost, kill, trades, quick, hp)], 2)
    forms["reply"] = (reply, fight)
    peer = rotate(np.c_[prev, prev])[:, :5]
    loss_s, kill_s, trade_s, quick_s, hp_s, fire_s = [
        x[i[:, None], peer] * prev for x in (lost, kill, trades, quick, hp, fire)
    ]
    wrong = np.c_[
        public,
        loss_s[i, v],
        kill_s[i, v],
        fire_s[i, v],
        quick_s[i, v],
        (quick_s * ally).max(1),
        (fire_s & ally).sum(1),
        (kill_s & ~loss_s).sum(1),
        trade_s.any(1),
        hp_s.sum(1),
        hp_s[i, v],
    ]
    np.testing.assert_allclose(reply[:, [-4, -3, -2]], wrong[:, [-4, -3, -2]])
    forms["swap"] = (wrong, np.concatenate([side, spatial(loss_s, kill_s, trade_s, quick_s, hp_s)], 2))
    delta = dist[:, :, 0] - dist[:, :, 1]
    travel = norm(x[:, 1, :, :3] - x[:, 0, :, :3])
    sane = (abs(delta) <= (2 * travel + 100)[:, None]).all(1)
    mover = ally & live & sane
    toward = (delta / 400).clip(-1.5, 1.5) * mover[:, None]
    shift = (toward > 0.4) & ((delta - delta[:, ::-1]) > 180) & (travel >= 150)[:, None]
    motion = np.stack(
        [
            (current * live[:, None]).sum(2),
            (current * live[:, None]).max(2),
            toward.sum(2),
            toward.max(2),
            shift.sum(2),
            (shift & (dist[:, :, 0] > dist[:, ::-1, 0])).sum(2),
        ],
        2,
    )
    moving = np.concatenate([fight, motion], 2)
    forms["move"] = (reply, moving)
    for k, (on, _) in versions.items():
        step, gun = on.reshape(len(r), 5, 2, 4).any(3).transpose(2, 0, 1)
        near = initial if k == "prior" else current
        sense = np.stack([(near * a[:, None]).sum(2) for a in (step, gun)], 2)
        forms[k] = (
            np.c_[reply, step.sum(1), gun.sum(1)],
            np.concatenate([moving, sense, score[k].reshape(len(r), 2, 10)], 2),
        )
    q.update(
        alive=live,
        counter=counter,
        counter_time=picks[i, v],
        trade=trades.any(1),
        gain=gain,
        death=lost.sum(1),
        helper_fire=(fire & ally).any(1),
        shift=shift.any(2),
        first_fire=shots.min(1),
    )
    return forms


def forecast(d, q, y, features, panels, branch=False):
    state, side = features
    r = q["r"]
    g, panel = folds(d, r)
    plant = y["plant"]
    event = plant.any(1)
    gap = side[:, 0] - side[:, 1]
    pool = np.c_[state, side.mean(1), np.abs(gap)]
    assert np.isfinite(pool).all()
    result = {}
    for s in panels:
        out = np.full((len(r), 5 if branch else 3), np.nan)
        for a, b in panel[s]:
            tr = a[g]
            te = b[g]
            u = pool[tr]
            X = np.c_[np.ones(len(r)), ((pool - u.mean(0)) / u.std(0).clip(0.05)).clip(-5, 5)]
            event_p = expit(X[te] @ logistic(X[tr], event[tr], penalty=100))
            out[te, 2] = expit(X[te] @ logistic(X[tr], q["win"][tr], penalty=100))
            if branch:
                shift = event[tr].astype(float)
                beta = logistic(np.c_[X[tr], 4 * shift], q["win"][tr], penalty=100)
                out[te, 3:] = expit((X[te] @ beta[:-1])[:, None] + np.array([0, 4]) * beta[-1])
            loc = tr & event
            A = (gap / np.sqrt((gap[loc] ** 2).mean(0)).clip(0.05)).clip(-5, 5)
            fit = np.c_[np.ones(2 * loc.sum()), np.vstack([A[loc], -A[loc]])]
            coef = logistic(fit, np.r_[plant[loc, 0], ~plant[loc, 0]], penalty=100)
            left = expit(A[te] @ coef[1:])
            out[te, :2] = event_p[:, None] * np.c_[left, 1 - left]
        assert np.isfinite(out).all()
        result[s] = out
    return result


def errors(p, y):
    actual = y["plant"]
    degree = p[:, :2]
    risk = degree.sum(1)
    any_event = actual.any(1)
    return dict(
        plant=((actual - degree) ** 2).sum(1) + (any_event - risk) ** 2,
        any=(any_event - risk) ** 2,
        win=(p[:, 2] - y["win"][:, 0]) ** 2,
        site=(degree[:, 0] / risk.clip(1.0e-12) - actual[:, 0]) ** 2,
    )


def scores(rows, d, q, y, bank):
    r = q["r"]
    initial = first(r, q["tick"], np.zeros(len(r)), r >= 0)
    for s, p in bank.items():
        loss = {k: errors(a, y) for k, a in p.items()}
        slices = dict(all=np.arange(len(r)), first=initial)
        if s == "strict":
            slices["no_death"] = np.flatnonzero((q["gain"] + q["death"]) == 0)
            slices["alert"] = np.flatnonzero(q["issued"] >= 0)
        for scope, ii in slices.items():
            ci = bootstrap(d, r[ii])
            for target in loss["fresh"]:
                ix = ii
                measure = ci
                if target == "site":
                    ix = ii[y["plant"][ii].any(1)]
                    measure = bootstrap(d, r[ix])
                for k in p:
                    if k in ("chain", "chain_feed") and target != "win":
                        continue
                    if scope in ("no_death", "alert") and (k != "fresh" or target not in ("plant", "win")):
                        continue
                    refs = ["stale"]
                    if k in ("chain", "chain_feed"):
                        refs = ["feed", "fresh"]
                    if k == "reply" and "swap" in p:
                        refs += ["swap"]
                    if k in ("reply", "move", "fresh", "blend"):
                        refs += ["feed"]
                    if k == "fresh":
                        refs += [h for h in ("reply", "move", "wrong", "prior") if h in p]
                    if k == "move":
                        refs += ["reply"]
                    if k == "blend" and target == "win":
                        continue
                    for h in refs:
                        if h == k:
                            continue
                        a = loss[k][target][ix]
                        b = loss[h][target][ix]
                        rows.append(
                            dict(
                                kind="brier",
                                split=s,
                                scope=scope,
                                target=target,
                                model=k,
                                ref=h,
                                n=len(ix),
                                brier=a.mean(),
                                base=b.mean(),
                                **measure(b - a),
                            )
                        )
            if s != "strict" or scope in ("no_death", "alert"):
                continue
            for k in ("frozen", "feed", "fresh", "blend"):
                v = p[k][ii, :2]
                side = v.argmax(1)
                peak = v.max(1)
                for low, high in [(0, 0.10), (0.10, 0.20), (0.20, 0.30), (0.30, 0.40), (0.40, 0.50), (0.50, 1.01)]:
                    pick = (peak >= low) & (peak < high)
                    w = ii[pick]
                    if len(w):
                        rows.append(
                            dict(
                                kind="peak",
                                split=s,
                                scope=scope,
                                target="plant",
                                model=k,
                                cut=low,
                                n=len(w),
                                pred=peak[pick].mean(),
                                rate=y["plant"][w, side[pick]].mean(),
                            )
                        )


def alerts(rows, d, q, y, p):
    ids = np.flatnonzero(q["issued"] >= 0)
    j = q["issued"][ids]
    hit = y["plant"][ids, j]
    lead = (q["lead"][ids] - AGE) / 64
    actual = hit.sum()
    early = hit & (lead >= 5)
    pred = p["fresh"][ids, j]
    stale = p["frozen"][ids, j]
    assert (stale >= 0.40).all()
    loss = y["loss"][ids, j]
    slot = q["anchor"][ids, j] - 5
    fall = q["alive"][ids, slot] & loss
    ct = q["win"][ids].astype(bool)
    any_event = y["plant"][ids].any(1)

    def describe(mask):
        correct = mask & hit
        return dict(
            n=int(mask.sum()),
            hits=int(correct.sum()),
            miss=int((mask & ~hit).sum()),
            other=int((mask & ~hit & any_event).sum()),
            five=int((early & mask).sum()),
            lead=np.median(lead[correct]) if correct.any() else np.nan,
            wins=int(ct[mask].sum()),
            shift=int(y["rotate"][ids, j][mask].sum()),
            anchor_loss=int(loss[mask].sum()),
            future_loss=int(fall[mask].sum()),
            lost_hits_future=int((correct & fall).sum()),
            lost_hits_ct_lost=int((correct & ~ct).sum()),
            vacancies=int(y["vacant"][ids, j][mask].sum()),
            old_pred=stale[mask].mean() if mask.any() else np.nan,
            rate=hit[mask].mean() if mask.any() else np.nan,
        )

    def record(k, cut, keep):
        for group, mask in (("kept", keep), ("withdrawn", ~keep)):
            if not mask.any():
                continue
            desc = describe(mask)
            score = p[k][ids, j] if k in p else pred
            rows.append(
                dict(
                    kind="alert",
                    split="strict",
                    scope=group,
                    target="plant",
                    model=k,
                    cut=cut,
                    pred=score[mask].mean(),
                    **desc,
                )
            )
        assert ((hit & keep).sum() + (hit & ~keep).sum()) == actual

    yes = np.ones(len(ids), bool)
    record("frozen", 0.40, yes)
    for k in ("stale", "feed", "reply", "move", "fresh", "blend"):
        for cut in (0.25, 0.30, 0.40):
            record(k, cut, p[k][ids, j] >= cut)
    canceled = pred < 0.30
    edge = q["gain"][ids] > q["death"][ids]
    counter = q["counter"][ids]
    flags = dict(
        counter=counter,
        trade=q["trade"][ids],
        edge=edge,
        shift_early=q["shift"][ids, j],
        ally_fire=q["helper_fire"][ids],
        no_deaths=(q["gain"][ids] + q["death"][ids]) == 0,
        seen=q["contacts"][ids] > 0,
        step=q["reports"][ids, 0] > 0,
        gun=q["reports"][ids, 1] > 0,
    )
    for k, mask in flags.items():
        for h, g in (("yes", mask), ("no", ~mask)):
            if not g.any():
                continue
            rows.append(
                dict(kind="group", split="strict", scope=h, target="plant", model=k, pred=pred[g].mean(), **describe(g))
            )
    for k, mask in dict(quick_kill=counter, ct_ahead=edge, trade_back=q["trade"][ids]).items():
        record(k, np.nan, ~mask)
    for k, label in (("fresh", pred), ("feed", p["feed"][ids, j]), ("blend", p["blend"][ids, j])):
        for l, h in [(0, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 1.01)]:
            a = (label >= l) & (label < h)
            if a.any():
                rows.append(
                    dict(
                        kind="calibration",
                        split="strict",
                        scope="issued",
                        target="plant",
                        model=k,
                        pred=label[a].mean(),
                        cut=l,
                        **describe(a),
                    )
                )
    for tag, mask in dict(
        cancel_correct=counter & canceled & ~hit,
        cancel_wrong=canceled & hit,
        save=~canceled & hit & early & q["shift"][ids, j],
        trade=q["trade"][ids] & hit,
        example=(q["tick"][ids] == 12991),
    ).items():
        for a in np.flatnonzero(mask)[:3]:
            i = ids[a]
            meta = d.iloc[q["r"][i]]
            print(
                tag,
                meta.demo,
                "R",
                meta["round"],
                "tick",
                q["tick"][i],
                "site",
                j[a] + 1,
                "ct",
                q["v"][i] - 4,
                "step_gun",
                q["reports"][i],
                "screens",
                q["contacts"][i],
                "impact",
                round(stale[a], 4),
                "new",
                round(pred[a], 4),
                "feed",
                round(p["feed"][i, j[a]], 4),
                "CT win impact/new",
                np.round([p["frozen"][i, 2], p["fresh"][i, 2]], 4),
                "first_fire",
                q["first_fire"][i],
                "own_kill",
                q["counter_time"][i],
                "enemy_lost",
                q["gain"][i],
                "ct_lost",
                q["death"][i],
                "ally_fire",
                q["helper_fire"][i],
                "rotation",
                q["shift"][i, j[a]],
                y["rotate"][i, j[a]],
                "anchor",
                slot[a] + 1,
                "died",
                loss[a],
                "after",
                fall[a],
                "win",
                ct[a],
                "actual",
                q["zone"][i] + 1,
                "plant_after_injury",
                q["lead"][i] / 64,
                "end",
                q["end"][i] / 64,
                flush=True,
            )


def main():
    ds = load()
    d = ds[0]
    t, y, forms = data(ds, 0)
    base = baseline(forms["full"])
    panels = ("strict", "teams", "maps")
    frozen = forecast(d, t, y, base, panels)
    r = t["r"]
    clock = t["tick"]
    risk = frozen["strict"][:, :2]
    ix = first(np.repeat(r, 2), np.repeat(clock, 2), risk.ravel(), risk.ravel() >= 0.4)
    t["issued"] = np.full(len(r), -1)
    t["issued"][ix // 2] = ix % 2
    eligible = (t["lead"] > AGE) & (t["end"] > AGE)
    rows = []
    for k, mask in (("total", r >= 0), ("settled", ~eligible), ("pending", eligible)):
        w = ix // 2
        w = w[mask[w]]
        j = t["issued"][w]
        hit = y["plant"][w, j]
        print(k, len(w), hit.sum(), flush=True)
        rows.append(
            dict(
                kind="impact",
                split="strict",
                scope=k,
                target="plant",
                model="frozen",
                n=len(w),
                hits=hit.sum(),
                miss=(~hit).sum(),
                rate=hit.mean(),
                pred=risk[w, j].mean(),
                wins=t["win"][w].sum(),
                lead=np.median(t["lead"][w[hit]]) / 64 if hit.any() else np.nan,
                five=(hit & (t["lead"][w] >= 320)).sum(),
            )
        )
    q = {k: v[eligible] for k, v in t.items() if isinstance(v, np.ndarray)}
    y = {k: v[eligible] for k, v in y.items()}
    forms = features(ds, q, tuple(a[eligible] for a in base))
    bank = {s: {"frozen": a[eligible]} for s, a in frozen.items()}
    for k, f in forms.items():
        for s, p in forecast(
            d, q, y, f, ("strict",) if k in ("wrong", "prior", "swap") else panels, branch=k == "feed"
        ).items():
            bank[s][k] = p
        print(k, round(errors(bank["strict"][k], y)["plant"].mean(), 6), flush=True)
    for p in bank.values():
        # Can the public feed revise plant probability and new cues just choose its site?
        for k, h in (("chain", "fresh"), ("chain_feed", "feed")):
            a = p[h][:, :2].sum(1)
            p[k] = p["feed"][:, :3].copy()
            p[k][:, 2] = p["feed"][:, 3] * (1 - a) + p["feed"][:, 4] * a
        p["blend"] = p["feed"][:, :3].copy()
        p["blend"][:, :2] = p["fresh"][:, :2] * (p["feed"][:, :2].sum(1) / p["fresh"][:, :2].sum(1))[:, None]
    scores(rows, d, q, y, bank)
    alerts(rows, d, q, y, bank["strict"])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "anglesiteview.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.kind == "brier") & (out.split == "strict") & (out.target == "plant") & (out.scope == "all"),
            ["model", "ref", "brier", "base", "gain", "low", "high"],
        ].to_string(index=False)
    )
    print(
        out.loc[
            (out.kind == "alert") & (out.scope == "withdrawn") & ((out.cut == 0.3) | out.cut.isna()),
            ["model", "n", "hits", "miss", "five", "wins", "pred", "rate"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
