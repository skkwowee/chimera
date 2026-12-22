"""Quartz. Does the earlier-round context survive a sudden casualty?

Primary fixed before scoring. Add half the log-odds difference between
Sumac Average and Rowan Credit at the last strictly earlier regular
preplant pause to Orchid Chain at every active gun kill. Cap the earlier
difference at +/-0.75 before halving. Compare on all strict development
kills and the first eligible 5v4 in a round. These corrections transfer
frozen estimates only. No held forecast is used in training. Sumac is a
long chain of heavily selected development screens. Differences between
it and Credit include earlier game history, tactical models, roster
adjustments and calibration. They cannot isolate any single source.
The selected models and development panels share data. Series intervals
condition on forecasts and ignore model selection and refit variation.

Empty history retains Chain. Start takes the first prior pause in the
round, Older the penultimate (or only) prior pause. Reverse negates the
correction. Online isolates Rowan's completed-round survival change and
Stream takes Sumac Average relative to Alder Both. Full omits the half
factor. Postplant clocks always reuse an earlier preplant forecast and
may be much older. Prior labels refer to already played rounds in a demo,
never the current result. Only one nearest pause can enter the primary.
All analyses concern offline spectator estimates, not player knowledge.

A numerical lead is erased by a tie or deficit after resolving all deaths
on a tick. A recovery restores a strictly positive lead by 512 ticks or
round end. Sustained loss ends with no lead, uninterrupted never loses
it. The 5v4 endpoint groups and realized scores are retrospective only.
No later death or duration enters an adjustment.

Split checks rebuild the outer masks and compare Isle (Orchid) with
Oak (archived historical sources), verify series disjointness, and for
Strict exclude both clubs, tournament and map. This checks the current
masks and row alignment, not every upstream fitting operation. Historical
designs were repeatedly chosen using these outcomes even where each
event and fit meets its temporal and fold constraints. Strict recomputes
Rowan Online, Kauri's frozen stage arithmetic and both final history
tilts, including truncation tests on the source activity summaries. Records carries only
the accumulated start updates there, Other leaves those out before
conversion to log odds. Stages use the respective replacement for Sumac
in the primary. These are accounting contrasts with no attribution claim.
Alone takes earlier Sumac without the casualty update, falling back to
0.5 if unavailable. Simple adds half the log odds of the past T score
after a symmetric Beta(3,3) prior, resetting at each side switch.
Teak independently refits a fixed tactical history block on permitted
training rounds, versus its matched score, resource and roster regression.
Transfer clipped four times the probability difference as a logit change
before halving. Rotate cycles equipment within team while retaining player history. Like
the main transfer these two controls leave a missing pause unchanged.
"""

import numpy as np
import pandas as pd
import teakbuy16 as teak
from history16 import development, load_forecasts
from kaurivalue16 import chain as stages
from kaurivalue16 import panel as audit
from kaurivalue16 import verify_history
from orchidvalue16 import OUT, evaluate, first, observed, panel, predictors, read
from scipy.special import expit, logit
from volleyfirst16 import folds


def verify(z):
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "islegrid-local.npz") as f, np.load(OUT / "oakgrid-local.npz") as g:
        r = f["r"]
        np.testing.assert_array_equal(r, g["r"])
        for s in ("strict", "teams", "maps", "extra"):
            use, groups = folds(d, r, n, s)
            for a in ("train", "test"):
                np.testing.assert_array_equal(f[s + "_" + a], g[s + "_" + a])
            tr, te = map(np.stack, zip(*[(u, v) for u, v in groups if v.any()], strict=True))
            np.testing.assert_array_equal(f[s + "_train"], tr)
            np.testing.assert_array_equal(f[s + "_test"], te)
            np.testing.assert_array_equal(te.sum(0), use)
            m = d.iloc[r]
            for a, b in zip(tr, te, strict=True):
                assert not set(m.series[a]) & set(m.series[b])
                if s == "strict":
                    assert not set(m["map"][a]) & set(m["map"][b])
                    assert not set(m.event[a]) & set(m.event[b])
                    assert not set(m.pair[a].str.split("|", regex=False).explode()) & set(
                        m.pair[b].str.split("|", regex=False).explode()
                    )
    for key in ["series", "demo", "round", "win", "map"]:
        np.testing.assert_array_equal(z["frame"][key], d.iloc[z["r"]][key])
    held, frame, stream, live, _, corr = audit()
    np.testing.assert_array_equal(held, r)
    verify_history(r)
    return stages(r, frame, stream, live, corr, "clock")[:2]


def scoreonly(z):
    d = development()[0]
    frame = d.groupby(["series", "demo", "round"], sort=False).head(1).copy()
    n = frame["round"].to_numpy()
    frame["phase"] = np.where(n <= 24, (n - 1) // 12, 2 + (n - 25) // 3)
    frame = frame.sort_values(["series", "demo", "round"])
    gp = frame.groupby(["series", "demo", "phase"])
    prior = gp.win.cumsum() - frame.win
    size = gp.cumcount()
    assert (prior <= size).all()
    # A symmetric beta(3,3) posterior from earlier T wins on this side.
    return logit(((prior + 3) / (size + 6)).loc[z["r"]].to_numpy()).clip(-0.75, 0.75)


def mechanics():
    a = teak.read()
    a["ids"] = teak.roster()[a["r"]]
    g = teak.roster_history(a)
    features = teak.histories(g, teak.response(g))
    return a, g, {k: features[k] for k in ["joint", "rotate"]}


def lookup(z, s, ix, bank, updates, learn):
    with np.load(OUT / "islegrid-local.npz") as f:
        r = f["r"]
        test = f[s + "_test"]
        keep = test.any(0)
        held = r[keep]
        j = np.searchsorted(r, z["r"][ix])
        np.testing.assert_array_equal(r[j], z["r"][ix])
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(f["row"], r)
        identity = f["r"][keep]
        tick = f["tick"][keep]
        live = f["live"][keep]
        start = f["start"][keep]
    with np.load(OUT / f"sumacblend-{s}-clock-local.npz") as f:
        np.testing.assert_array_equal(f["r"], held)
        avg = f["average"]
        both = f["both"]
        history = f["history"]
    with np.load(OUT / f"rowanblend-{s}-clock-local.npz") as f:
        np.testing.assert_array_equal(f["r"], held)
        credit = f["credit"]
        online = f["online"]
    assert (np.diff(identity) >= 0).all()
    assert (np.diff(tick)[np.diff(identity) == 0] > 0).all()
    who = z["r"][ix]
    now = z["tick"][ix]
    lo, hi = np.searchsorted(identity, [who, who + 1])
    last = np.array([a + np.searchsorted(tick[a:b], c, side="left") - 1 for a, b, c in zip(lo, hi, now, strict=True)])
    use = last >= lo
    assert (tick[last[use]] < now[use]).all()
    late = (last + 1) < hi
    assert (tick[last[late] + 1] >= now[late]).all()
    np.testing.assert_array_equal(identity[last[use]], who[use])
    np.testing.assert_array_equal(start[last[use]], z["start"][ix[use]])
    np.testing.assert_array_equal(test[:, keep][:, last[use]], test[:, j[use]])
    assert (live[last[use]] >= (z["x"][ix[use], 1, :, 5] > 0)).all()
    age = np.full(len(ix), -1)
    age[use] = now[use] - tick[last[use]]

    def odds(p):
        return logit(p.clip(0.001, 0.999))

    def transfer(a, b, idx=last):
        x = np.zeros(len(ix))
        x[use] = (odds(a[idx[use]]) - odds(b[idx[use]])).clip(-0.75, 0.75)
        return x

    delta = transfer(avg, credit)
    terms = dict(
        previous=delta,
        reverse=-delta,
        full=2 * delta,
        start=transfer(avg, credit, lo),
        older=transfer(avg, credit, np.maximum(lo, last - 1)),
        online=transfer(online, credit),
        stream=transfer(avg, both),
        history=transfer(history, credit),
    )
    if s == "strict":
        np.testing.assert_allclose(bank["sumac"], avg)
        np.testing.assert_allclose(bank["credit"], credit)
        for tag in ["linden", "juniper", "maple", "spruce", "beech", "alder"]:
            terms[tag] = transfer(bank[tag], credit)
        total = sum(updates.values())
        terms["records"] = transfer((credit + total).clip(0.001, 0.999), credit)
        terms["other"] = transfer((avg - total).clip(0.001, 0.999), credit)
    a, g, features = learn
    np.testing.assert_array_equal(a["r"], r)
    pred = teak.predict(g, a["flags"][s], features)
    for tag, name in [("joint", "teak"), ("rotate", "rotate")]:
        val = 4 * (pred[tag] - pred["base"])[g["idx"][keep]]
        assert np.isfinite(val).all()
        x = np.zeros(len(ix))
        x[use] = val[last[use]].clip(-0.75, 0.75)
        terms[name] = x
    own = np.full(len(ix), 0.5)
    own[use] = avg[last[use]]
    return terms, age, own


def history(z):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    deaths = events[(events[:, 5] == 1) & (events[:, 3] >= 0)]
    lo, hi = np.searchsorted(deaths[:, 0], [z["r"], z["r"] + 1])
    when = np.full(len(lo), 513)
    final = np.zeros(len(lo), int)
    recover = np.full(len(lo), 513)
    for k in np.flatnonzero(z["active"] & (z["left"] - z["right"] == 1)):
        dt = deaths[lo[k] : hi[k], 1] - z["tick"][k]
        take = (dt > 0) & (dt <= 512)
        time, j = np.unique(dt[take], return_inverse=True)
        vict = deaths[lo[k] : hi[k], 3][take]
        moves = np.where(vict // 5 == z["i"][k] // 5, -1.0, 1.0)
        lead = np.bincount(j, weights=moves).cumsum() + 1
        final[k] = lead[-1] if len(lead) else 1
        loss = time[lead <= 0]
        if len(loss):
            when[k] = loss[0]
            recover[k] = time[(lead > 0) & (time > loss[0])].min(initial=513)
    return when, final, recover


def combine(chain, delta):
    return {k: np.where(v != 0, expit(logit(chain) + 0.5 * v), chain) for k, v in delta.items()}


def main():
    z = read()
    frozen, updates = verify(z)
    simple = scoreonly(z)
    learn = mechanics()
    raw, x = predictors(z)
    obs, loss, shot = observed(z)
    tie, margin, reclaim = history(z)
    rows = []
    for s in ("strict", "teams", "maps", "extra"):
        ix, base, _ = panel(z, obs, loss, shot, raw, x, s)
        prior, age, own = lookup(z, s, ix, frozen, updates, learn)
        prior["simple"] = simple[ix]
        bank = combine(base["chain"], prior)
        bank["chain"] = base["chain"]
        bank["alone"] = own
        head = first(z["r"][ix], z["tick"][ix], -ix)
        opening = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        scopes = dict(all=np.arange(len(ix)), opening=opening, later=np.setdiff1d(np.arange(len(ix)), head))
        if s == "strict":
            assert len(opening) == 1776
            scopes.update(
                reset=np.flatnonzero(z["frame"]["round"].to_numpy()[ix] == 1),
                pre=np.flatnonzero(~z["plant"][ix]),
                post=np.flatnonzero(z["plant"][ix]),
                fresh=np.flatnonzero((age > 0) & (age <= 320)),
                stale=np.flatnonzero(age > 320),
                uninterrupted=opening[tie[ix[opening]] > 512],
                recovery=opening[(tie[ix[opening]] <= 512) & (margin[ix[opening]] > 0)],
                sustained=opening[margin[ix[opening]] <= 0],
                half1=np.flatnonzero(z["frame"]["round"].to_numpy()[ix] <= 12),
                half2=np.flatnonzero(z["frame"]["round"].to_numpy()[ix] > 12),
            )
        for key, g in scopes.items():
            frame = z["frame"].iloc[ix[g]].reset_index(drop=True)
            t = ix[g]
            tests = [("chain", "previous")]
            if key in ["all", "opening"]:
                tests.append(("rotate", "teak"))
                tests.extend([(k, "previous") for k in ["older", "full", "reverse", "start", "simple"]])
                tests.extend([("chain", k) for k in [*prior, "alone"] if k != "previous"])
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
            if start == len(rows):
                continue
            row = rows[start]
            row.update(earlier=(age[g] > 0).sum(), median_age=np.median(age[g][age[g] > 0]) / 64)
            if key in ("opening", "recovery", "sustained", "uninterrupted"):
                own = z["sign"][t] > 0
                row.update(
                    hero_win=np.mean(np.where(own, frame.win, 1 - frame.win)),
                    hero_pred=np.mean(np.where(own, bank["previous"][g], 1 - bank["previous"][g])),
                    erased=(tie[t] <= 512).sum(),
                    regained=(reclaim[t] <= 512).sum(),
                )
            print(s, key, len(g), *(round(row[k], 7) for k in ["base", "score", "gain", "low", "high"]), flush=True)
            if s == "strict" and key in ("recovery", "sustained"):
                for b in g[np.argsort(-abs(bank["previous"][g] - bank["chain"][g]))[:2]]:
                    j = ix[b]
                    print(
                        "case",
                        z["kills"][j],
                        z["frame"]["map"].iat[j],
                        z["frame"]["round"].iat[j],
                        z["frame"].win.iat[j],
                        bank["chain"][b],
                        bank["previous"][b],
                        age[b],
                        tie[j],
                        reclaim[j],
                        margin[j],
                    )
    pd.DataFrame(rows).to_csv(OUT / "quartzvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
