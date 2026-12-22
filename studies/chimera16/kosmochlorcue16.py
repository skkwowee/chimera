"""Kosmochlor. Whose recent shots and wounds predict the next hit?

Development only, spectator. Omphacite's broad sample consists of a gun
report without opposing gun damage followed by the same player's next
report in 1..15 ticks. Score immediate opposing damage on that next report
given a retry. Do not use its observed delay in forecasting. Consecutive
pairs can overlap. In the main Jadeite sample forecast at the outside
shooter's first miss after a helper wound with no requirement to retry.
The scheduled bound and trio interruption rules are unchanged. Combine
each hit forecast with the same Jadeite Named distribution of retry times.

Rival means the living enemy closest to the shooter's view angle at the
observed pose. Use the pose's live mask in Broad and the updated mask in
Jadeite. No evidence about actual target selection or perception. Simple
is Omphacite. Actor adds the last opposing gun damage given and taken by
the shooter and their last opposing kill. Roster adds gun damage given
and taken by the rival, Fire adds their gun report. Pair adds directed
gun damage in both directions between these two. Quiet omits the rival
gun report from Pair. Use only events before the miss. Stale shifts this
history back 32 ticks, Other substitutes the second closest enemy by
view where available. Swap changes only the directed pair history, Sound
only the rival report. These fixed-fit probes leave current angles intact.

Prices predict actor-side round victory. For Broad the resources model
uses pose equipment, health and roster, then a training-only conditional
round model adds a next-hit flag. Integrate over each forecast, with an
observed-flag Oracle for diagnosis. Main uses Jadeite's conditional prices,
holding later conversion given another miss fixed. Direct includes the
observed cues. No causal interpretation.

All fits respect the Jadeite demo splits. First selects the earliest
eligible clock in a round. Alive excludes rivals who died by the miss
after the latest pose. Multi requires another opposing candidate. Series
intervals are 10,000 fixed-forecast bootstrap resamples without adjustment
for multiple comparisons. Positive loss difference favors the second
arm. Calibration and alarms show forecast and observed rates. Alarm
lead is median seconds on hits at 64 Hz. First crossing per round with
highest probability at that tick. Examples are retrospective.
"""

import jadeitecue16 as g
import numpy as np
import omphacitecue16 as m
import pandas as pd
from hedenbergitecue16 import position


def events():
    with np.load(m.OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    shot = (src >= 0) & (gun == 1) & (kind == 2)
    opp = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    damage = opp & (gun == 1) & (kind == 0) & (hp > 0)
    kill = opp & (kind == 1)

    def clock(mask, ids):
        return np.sort((100 * r[mask].astype(np.int64) + ids[mask]) * 10**7 + t[mask])

    return dict(
        shot=clock(shot, src),
        give=clock(damage, src),
        take=clock(damage, dst),
        kill=clock(kill, src),
        dead=clock((kind == 1) & (dst >= 0), dst),
        pair=clock(damage, 10 * src + dst),
    )


def history(clock, r, t, u, x, age, alive, simple):
    j = np.arange(len(r))
    p, v = position(x[:, None], 0)
    vec = p - p[j, u, None, :]
    vec[:, :, 2] -= 16
    dist = np.linalg.norm(vec, axis=-1).clip(1)
    facing = ((vec * v[j, u, None, :]).sum(2) / dist).clip(-1, 1)
    order = np.argsort(-np.where(alive, facing, -2), axis=1, kind="stable")
    best = order[:, 0]
    multi = alive.sum(1) > 1
    other = np.where(multi, order[:, 1], best)
    assert np.all(alive[j, best])

    def lag(key, who, shift=0):
        z = clock[key]
        now = (100 * r.astype(np.int64) + who) * 10**7 + t - shift
        k = np.searchsorted(z, now, side="left")
        return np.where(k > 0, now - z[np.maximum(k - 1, 0)], 999).clip(1, 999)

    def all_lags(target, shift):
        return np.column_stack(
            [
                lag(key, who, shift)
                for key, who in (
                    ("give", u),
                    ("take", u),
                    ("kill", u),
                    ("shot", target),
                    ("take", target),
                    ("give", target),
                    ("pair", 10 * u + target),
                    ("pair", 10 * target + u),
                )
            ]
        )

    ages = all_lags(best, 0)
    substitute = all_lags(other, 0)

    def augment(a):
        dec = np.exp(-a / 16)
        return np.stack([dec, a <= 10, dec * simple[:, 0, None]], axis=2)

    gone = (lag("dead", best, -1) - 1) <= age
    return dict(
        simple=simple,
        current=augment(ages),
        old=augment(all_lags(best, 32)),
        other=augment(substitute),
        ages=ages,
        actor=u,
        rival=best,
        multi=multi,
        alive=~gone,
        t=t,
        r=r,
        age=age,
    )


def resources(u, x):
    j = np.arange(len(u))
    ally = u[:, None] // 5 == np.arange(10)[None, :] // 5
    a = x[j, u]
    cols = [u < 5, a[:, 5] / 100, a[:, 7] / 4500, a[:, 13]]
    for mask in (ally, ~ally):
        live = mask & (x[:, :, 5] > 0)
        cols.extend([live.sum(1), (x[:, :, 5] * live).sum(1) / 100, (x[:, :, 7] * live).sum(1) / 4500])
    return np.column_stack(cols)


def acquire(d, z, r, s, X):
    clock = events()
    ids, t, u, x, age, gap, alive, actual, success = m.extra()
    broad = history(clock, ids, t, u, x, age, alive, m.featurize(x, u, age, gap, alive))
    order = np.lexsort((u, t, ids))
    first = order[np.unique(ids[order], return_index=True)[1]]
    names = d.groupby(["series", "demo"]).ngroup().to_numpy()
    index, ix = np.unique(names[np.r_[r, z["r"]]], return_index=True)
    assert np.isin(names[ids], index).all()
    code = ix[np.searchsorted(index, names[ids])]
    # Schedule-independent rival match on a later hit, diagnostic only.
    at = (100 * ids.astype(np.int64) + 10 * u + broad["rival"]) * 10**7 + t + actual
    specific = np.isin(at, clock["pair"])
    assert not np.any(specific & ~success)
    broad.update(
        first=first,
        win=d.win.to_numpy()[ids] == (u < 5),
        core=resources(u, x),
        ids=code,
        y=success,
        delay=actual,
        exact=specific,
        frame=d.iloc[ids].reset_index(drop=True),
    )
    q = s["q"]
    pose = s["poses"][q]
    actor = s["actor"][q]
    age = s["lag"][q]
    enemy = s["candidates"][q]
    simple = m.featurize(pose, actor, age, X["gap"][q], enemy)
    main = history(clock, s["r"][q], s["now"][q], actor, pose, age, enemy, simple)
    sourcekey = m.identity(ids, u, t)
    targetkey = m.identity(main["r"], actor, main["t"])
    matched = np.searchsorted(sourcekey, targetkey).clip(0, len(sourcekey) - 1)
    retries = s["retry"][q] < 999
    np.testing.assert_array_equal(sourcekey[matched[retries]], targetkey[retries])
    np.testing.assert_array_equal(success[matched[retries]], X["instant"][q[retries]])
    main.update(
        first=g.crossing(s, np.arange(len(q)), np.zeros(len(q))),
        win=s["win"][q],
        y=X["instant"][q],
        delay=s["retry"][q],
        frame=z["frame"].iloc[s["a"][q] - s["n"]],
    )
    for label, bank in (("broad", broad), ("main", main)):
        print(
            label,
            len(bank["y"]),
            bank["y"].sum(),
            "alive",
            bank["alive"].sum(),
            "multi",
            bank["multi"].sum(),
            "recent",
            np.sum(bank["ages"] <= 16, axis=0),
            flush=True,
        )
    print("matched target on next damage", specific.sum(), "over", success.sum(), flush=True)
    return broad, main


ARMS = {
    "simple": [],
    "actor": [0, 1, 2],
    "roster": [0, 1, 2, 4, 5],
    "fire": list(range(6)),
    "quiet": [0, 1, 2, 4, 5, 6, 7],
    "pair": list(range(8)),
}


def design(bank, columns, form="current", index=slice(None)):
    simple = bank["simple"][index]
    if not columns:
        return simple
    base = bank["current"][index]
    if form in ("other", "old"):
        base = bank[form][index]
    elif form in ("swap", "sound"):
        base = base.copy()
        sub = [6, 7] if form == "swap" else [3]
        base[:, sub] = bank["other"][index][:, sub]
    return np.c_[simple, base[:, columns].reshape(len(base), -1)]


def pricing(broad, tr, te, probs):
    x, std = m.transform(broad["core"], tr)
    test = std(broad["core"][te])
    y = broad["win"][tr]
    hit = broad["y"]
    price = m.logistic(np.c_[x, hit[tr] * 4.0], y, penalty=60)
    p = m.expit((test @ price[:-1])[:, None] + 4 * price[-1] * np.arange(2))

    def mix(u):
        return p[:, 0] + u * (p[:, 1] - p[:, 0])

    v = {k: mix(probs[k][te]) for k in ("simple", "fire", "pair")}
    v["oracle"] = mix(hit[te])
    v["resources"] = m.expit(test @ m.logistic(x, y, penalty=60))
    raw = np.c_[broad["core"], broad["simple"], broad["current"][:, :, 0]]
    a, st = m.transform(raw, tr)
    v["direct"] = m.expit(st(raw[te]) @ m.logistic(a, y, penalty=110))
    return v


def fit(s, F, X, broad, main, cv, wide):
    q = s["q"]
    a = s["a"]
    trial = m.passage(s)
    bpred, mpred, bwin, mwin = {}, {}, {}, {}

    def assign(bank, k, index, v):
        if k not in bank:
            bank[k] = np.full(len(index), np.nan)
        bank[k][index] = v

    cols = ["simple", "fire", "pair", "quiet"] + (["actor", "roster"] if wide else [])
    raw = {k: design(broad, ARMS[k]) for k in cols}
    for train, test in zip(*cv, strict=True):
        use = train[broad["ids"]]
        check = test[broad["ids"]]
        assert not (use & check).any()
        tr = train[a] & (a < s["n"]) & s["available"] & ~s["dead"]
        held = test[a[q]]
        te = q[held]
        conditional = {}
        for k in cols:
            model = m.learn(raw[k], broad["y"], use)
            assign(bpred, k, check, model(raw[k][check]))
            conditional[k] = model(design(main, ARMS[k])[held])
            if wide and k == "pair":
                for tag in ("old", "other", "sound", "swap"):
                    assign(bpred, tag, check, model(design(broad, ARMS[k], tag, check)))
                    conditional[tag] = model(design(main, ARMS[k], tag)[held])
        for name, v in pricing(broad, use, check, bpred).items():
            assign(bwin, name, check, v)
        if not len(te):
            continue
        hazard = m.rate(s, F, X, tr, te, trial)
        tree = g.branches(s, F, X, tr, te, {"named": hazard})
        miss = hazard - tree["named"][:, :, 1]
        tail = tree["named"][:, :, 2] / miss.clip(1e-15)
        forms = {}
        for name, v in conditional.items():
            hit = hazard * v[:, None]
            assign(mpred, name, held, hit.sum(1))
            if name in ("simple", "pair", "fire"):
                forms[name] = np.stack([hazard, hit, tail * (hazard - hit)], axis=2)
        assign(mpred, "named", held, tree["named"][:, :, 1].sum(1))
        comparator, odds = g.direct(s, F, X, tr, te)
        assign(mpred, "direct", held, comparator[:, 2])
        values = g.rounds(
            s,
            F,
            X,
            tr,
            te,
            dict(pulse=forms["simple"], combined=forms["fire"], named=tree["named"], adaptive=forms["pair"]),
        )
        for k, name in (("pulse", "simple"), ("combined", "fire"), ("adaptive", "pair")):
            values[name] = values.pop(k)
        values["direct"] = odds
        for k, v in values.items():
            assign(mwin, k, held, v)
    for bank in (bpred, mpred, bwin, mwin):
        assert all(np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1 for v in bank.values())
    return bpred, mpred, bwin, mwin


def summarize(rows, bank, panel, split, scope, idx, one, two, y, pred):
    if one not in pred or two not in pred:
        return
    g.summarize(
        rows,
        bank["frame"].iloc[idx],
        panel,
        split,
        scope,
        one + "_vs_" + two,
        ["actor_side" if "win" in panel else "immediate"],
        ((pred[one][idx] - y[idx]) ** 2)[:, None],
        ((pred[two][idx] - y[idx]) ** 2)[:, None],
    )


def alarms(rows, bank, domain, pred):
    r, t, u = bank["r"], bank["t"], bank["actor"]
    y = bank["y"]
    cut = 0.30 if domain == "broad" else 0.15
    for name in ("simple", "fire", "pair", "direct"):
        if name not in pred:
            continue
        p = pred[name]
        cross = np.flatnonzero(p >= cut)
        if not len(cross):
            continue
        order = cross[np.lexsort((-p[cross], t[cross], r[cross]))]
        idx = order[np.unique(r[order], return_index=True)[1]]
        good = y[idx]
        rows.append(
            dict(
                panel=domain + "_alarm",
                split="strict",
                scope="round",
                design=name,
                endpoint="immediate",
                n=len(idx),
                one=p[idx].mean(),
                two=good.mean(),
                threshold=cut,
                hits=good.sum(),
                rounds=len(bank["first"]),
                median_s=np.median(bank["delay"][idx[good]]) / 64 if good.any() else np.nan,
            )
        )
        if name != "pair":
            continue
        for label, mask in (
            ("hit", good),
            ("miss", ~good & (bank["delay"][idx] < 999)),
            ("absent", bank["delay"][idx] == 999),
        ):
            if not mask.any():
                continue
            eligible = idx[mask]
            k = eligible[np.argmax(p[eligible] - pred["simple"][eligible])]
            row = bank["frame"].iloc[k]
            print(
                "example",
                domain,
                label,
                row.series,
                row.demo,
                row["round"],
                t[k],
                g.slot(u[k]),
                g.slot(bank["rival"][k]),
                "lags fire pair",
                bank["ages"][k, [3, 6, 7]],
                "prob",
                np.round([pred["simple"][k], p[k]], 5),
                "delay",
                bank["delay"][k],
                "same",
                bank["exact"][k] if domain == "broad" else "NA",
                "win",
                bank["win"][k],
                flush=True,
            )


def report(rows, bank, domain, split, pred, values):
    y = bank["y"]
    all0 = np.arange(len(y))
    alive = bank["alive"]
    multi = bank["multi"]
    ages = bank["ages"]
    prior = ages <= 16
    paired = prior[:, 6] | prior[:, 7]
    scopes = dict(all=all0, first=bank["first"])
    if split == "strict":
        scopes.update(
            alive=np.flatnonzero(alive),
            multi_live=np.flatnonzero(multi & alive),
            recent=np.flatnonzero(paired & alive),
            unpaired=np.flatnonzero(~paired & alive),
        )
        if domain == "main":
            scopes["unique"] = np.unique(m.identity(bank["r"], bank["actor"], bank["t"]), return_index=True)[1]
    for scope, idx in scopes.items():
        arms = [("simple", "pair"), ("fire", "pair"), ("quiet", "pair")]
        if scope in ("all", "first", "multi_live"):
            arms += [
                ("simple", "actor"),
                ("actor", "roster"),
                ("roster", "fire"),
                ("simple", "fire"),
                ("other", "pair"),
                ("old", "pair"),
                ("sound", "pair"),
                ("swap", "pair"),
                ("direct", "pair"),
                ("named", "pair"),
            ]
        for one, two in arms:
            summarize(rows, bank, domain, split, scope, idx, one, two, y, pred)
        if scope in ("all", "first"):
            for one in ("resources", "direct", "simple", "fire", "oracle", "named"):
                summarize(rows, bank, domain + "_win", split, scope, idx, one, "pair", bank["win"], values)
    if split != "strict":
        return
    for tag in ("simple", "fire", "pair"):
        g.summarize(
            rows, bank["frame"], domain + "_cal", split, "all", tag, ["immediate"], pred[tag][:, None], y[:, None]
        )
    for tag, mask in (
        ("dead", ~alive),
        ("mutual", prior[:, 6] & prior[:, 7] & alive),
        ("gave", prior[:, 6] & ~prior[:, 7] & alive),
        ("took", ~prior[:, 6] & prior[:, 7] & alive),
        ("gun", ~paired & prior[:, 3] & alive),
        ("quiet", ~paired & ~prior[:, 3] & alive),
    ):
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        rows.append(
            dict(
                panel=domain + "_strata",
                split="strict",
                scope=tag,
                design="pair",
                endpoint="immediate",
                n=len(idx),
                one=pred["pair"][idx].mean(),
                two=y[idx].mean(),
                hits=y[idx].sum(),
                simple=pred["simple"][idx].mean(),
                targeted=bank["exact"][idx].sum() if domain == "broad" else np.nan,
                win=bank["win"][idx].mean(),
            )
        )
    alarms(rows, bank, domain, pred)


def main():
    d, z, r, o, w, b, s = g.setup()
    F = g.design(z, o, w, b, s)
    X = g.inputs(o, s)
    broad, main = acquire(d, z, r, s, X)
    rows = []
    for split, cv in g.clocks(d, z, r):
        bpred, mpred, bwin, mwin = fit(s, F, X, broad, main, cv, split == "strict")
        report(rows, broad, "broad", split, bpred, bwin)
        report(rows, main, "main", split, mpred, mwin)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "kosmochlorcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
