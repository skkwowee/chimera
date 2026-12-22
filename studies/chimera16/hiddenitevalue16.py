"""Hiddenite. What does a known nonlethal wound tell us about the next fight?

Primary before scoring: own-side round win Brier of Measure vs Hidden
in strict development transfer. Decision is exactly 128 ticks AFTER
the initial gun injury. Include each still-live player who lost HP after
the original hit, in a continuing round with both teams represented.
Hidden observes every other player's HP, original focal HP, the fact
of additional HP loss but not its size, roster, equipment, objective,
shot timing and estimated mutual angles at the new clock. Measure adds
only current focal HP. Knee adds a <=30 indicator, a spline and an
interaction with current exposure. Thirty is a diagnostic knot, not a
physical damage threshold. Delayed injuries include utility and falls.

Impute applies Measure with the earlier held Race prediction of mean HP
given a nonlethal injury. It uses the same now-known survivor and wound
status. Neither Impute nor any other model is a forecast made at the
original impact. No held predictions are used in any refit. Other targets
are opposing gun damage to this player in the next 192 ticks, dying to
opposing gunfire in that period, and fatal first damage. Fatal first
requires a gun death at the same tick as the first opposing gun hit,
not a single bullet. The conditional channel is fit and scored only on
future hits to explain conversion; it is never a prospective alert.

Strict excludes event, teams and map. Clean removes shared players too.
Other panels overlap. First breaks player and tick ties by row order.
Wounded player observations have equal mass; overlapping injury windows
can describe the same harm. Intervals resample series at fixed fits.
A separate, subsequent impact forecast predicts the joint event of
additional damage while surviving to +128 then dying to first opposing
gun damage through +320. Score all live slots at impact. Unavailable
second decisions including round ends are event negatives. Prior Race
supplies held wound probabilities. An in-fold logit estimates conversion
among additionally hurt survivors, including those in resolved rounds.
Multiply at test time. Mean and Knot impute expected HP conditional on
wounding rather than observing the future. The mean approximation need
not preserve a nonlinear threshold. No held forecasts enter fitting.
At +128 the .40 call selects earliest alert per round, ties to greater
probability then row order; all calls including misses are scored.
After checking warning time, fit Buffered requiring 32-192 ticks of
lead. Use a separate .15 first per round call for this rarer event.
Earlier hits remain failures. Novel counts fatal first hits by attackers
who did not deal an opposing gun hit to this player over the preceding
128 ticks; this need not be their first interaction.
No claims of intent, actual perception or causal value.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, SPLIT, boot, v
from cedarview16 import events
from dioptasenet16 import future
from prehnitenet16 import path
from salalbank16 import geometry
from scipy.special import expit


def samples(z):
    t, d, r = z["t"], z["d"], z["r"]
    e = t["e"]
    now = t["clock"] + 128
    order = t["order"]
    n = len(r)
    row = np.arange(n)
    with np.load(OUT / "refugegrid-local.npz") as f:
        np.testing.assert_array_equal(t["clock"], f["tick"][e])
        rem = f["remaining"][e] - 128
        plant = f["plant"][e] - now
        idx = f["off"].searchsorted(128)
        assert f["off"][idx] == 128
        cur = f["x"][e, idx][row[:, None], order]
    hp = cur[:, :, 5]
    initial = t["pos"][:, :, 3, 5]
    live = hp > 0
    agree = (live == (t["dt"] > 128)).all(1)
    use = (rem > 0) & live.reshape(n, 2, 5).any(2).all(1) & agree
    injured = (hp < initial) & live
    a, j = np.where(use[:, None] & injured)
    print(
        "clock, wound clocks, observations, mismatch",
        use.sum(),
        len(np.unique(a)),
        len(a),
        sum((rem > 0) & ~agree),
        flush=True,
    )
    r0 = r[a]
    who = order[a, j]
    ev, fall, killer, gun = events(d, t)
    dt = fall[r0, who] - now[a]
    assert (dt > 0).all()
    murderer = killer[r0, who]
    lethal = gun[r0, who] & (dt <= 192) & (murderer >= 0) & (murderer // 5 != who // 5)
    valid = ev[
        (ev[:, 2] >= 0)
        & (ev[:, 3] >= 0)
        & (ev[:, 2] // 5 != ev[:, 3] // 5)
        & (ev[:, 4] == 1)
        & (ev[:, 5] == 0)
        & (ev[:, 6] > 0)
    ]
    shots = ev[(ev[:, 2] >= 0) & (ev[:, 4] == 1) & (ev[:, 5] == 2)]

    def intervals(tab, slot):
        keys = tab[:, 0].astype(np.int64) * 10 + tab[:, slot]
        assert tab[:, 1].max() < 10**8
        seq = np.lexsort((tab[:, 1], keys))
        q = r0 * 10 + who
        lookup = keys[seq] * 10**8 + tab[seq, 1]
        point = q * 10**8 + now[a]
        k = lookup.searchsorted(point, side="right")
        gap = np.r_[lookup, 10**15][k] - point
        age = point - np.r_[-(10**15), lookup][k]
        return gap.clip(0, 9999), age.clip(0, 9999)

    gap, age = intervals(valid, 3)
    _, fire = intervals(shots, 2)
    same = gap == dt
    hit = gap <= 192
    immediate = lethal & same
    print("lethal without hurt", sum(lethal & ~hit), flush=True)
    y = dict(
        win=np.where(j < 5, z["y"][a], 1 - z["y"][a]), hit=hit, death=lethal, firstkill=immediate, conditional=immediate
    )
    # Geometry sees only current poses. Reuse one sample for all wounded slots.
    ids, ix = np.unique(a, return_inverse=True)
    g = geometry(d, cur[ids, None], r[ids], z["clock"][ids, None] + 2)[:, 0]
    slot = np.arange(10)
    friend = (slot // 5 == j[:, None] // 5) & (slot != j[:, None]) & live[a]
    enemy = (slot // 5 != j[:, None] // 5) & live[a]

    def peak(x, mask=enemy):
        return (x * mask).max(1)

    p = g[ix, j]
    q = g[ix, :, j]
    expo = peak(q[:, :, 6])
    tone = peak(p[:, :, 6])
    pos = cur[a, j]
    time = z["clock"][a] + 2
    attack = who < 5
    old = initial[a, j] / 100
    value = hp[a, j] / 100
    loss = old - value

    def side(mask):
        total = lambda x: (mask * x).sum(1)
        return np.c_[
            mask.sum(1),
            total(hp[a]) / 100,
            total(cur[a, :, 7]) / 4500,
            total(injured[a]),
            peak(p[:, :, 0], mask),
            peak(p[:, :, 1] * p[:, :, 0], mask),
        ]

    peers = side(friend)
    opponents = side(enemy)
    gone = t["live"][a] & ~live[a]
    same_team = slot // 5 == j[:, None] // 5
    losses = np.c_[(gone & same_team).sum(1), (gone & ~same_team).sum(1)]
    # Remove current HP only. Report lag of last gun injury but never the amount.
    raw = np.c_[
        attack,
        time,
        (attack * 2.0 - 1) * np.exp(-np.maximum(115 - time, 0) / 20),
        plant[a] <= 0,
        attack * (plant[a] <= 0),
        (-plant[a]).clip(0) / 64,
        peers,
        opponents,
        losses,
        old,
        old <= 0.3,
        pos[:, 6] / 100,
        pos[:, 7] / 4500,
        pos[:, 8],
        pos[:, 9],
        pos[:, 14],
        j == t["hero"][a],
        j == t["threat"][a],
        np.exp(-age / 24),
        age <= 8,
        age > 127,
        np.exp(-fire / 24),
        expo,
        tone,
        peak(q[:, :, 3]),
        peak(p[:, :, 3]),
        peak(q[:, :, 0] * q[:, :, 3]),
        peak(p[:, :, 0] * p[:, :, 4]),
        expo * tone,
        np.linalg.norm(pos[:, :3] - t["pos"][a, j, 3, :3], axis=1) / 500,
    ]
    assert np.isfinite(raw).all()
    return dict(
        a=a,
        j=j,
        r=r0,
        tick=now[a],
        who=who,
        d=d,
        old=old,
        hp=value,
        target=y,
        basic=raw,
        expo=expo,
        tone=tone,
        age=age,
        material=pos[:, 7],
        gap=gap,
        dt=dt,
        change=loss,
        drops=losses.sum(1),
        samecount=peers[:, 0] + 1 == opponents[:, 0],
    )


def study(z, x, s):
    i, j = x["a"], x["j"]
    with np.load(path(s, "race")) as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        wounded = f["wound"][i, j]
        lost = f["cost"][i, j]
    estimate = x["old"] * (1 - lost / wounded.clip(1.0e-7)).clip(0, 1)
    assert (wounded > 0).all()
    raw = x["basic"]
    value = x["hp"]
    extra = np.c_[value <= 0.3, (0.3 - value).clip(0), x["expo"] * (value <= 0.3)]
    splits = v.splits(z["d"], z["t"], s)
    targets = x["target"]
    result = {k: {m: np.full(len(i), np.nan) for m in ["hidden", "measure", "knee", "impute"]} for k in targets}
    for tr, te in zip(*splits, strict=True):
        assert not (tr & te).any()
        a, b = tr[i], te[i]
        base = v.intercept(v.design(raw, a))
        mu = value[a].mean()
        sigma = value[a].std().clip(0.05)
        hp = (value - mu) / sigma
        imp = (estimate - mu) / sigma
        supply = np.c_[base, hp]
        full = np.c_[supply, 0.6 * v.design(extra, a)]
        for task, y in targets.items():
            obs = targets["hit"] if task == "conditional" else np.ones(len(y), bool)
            u, w = a & obs, b & obs
            target = y[u].astype(float)
            pred = result[task]
            pred["hidden"][w] = expit(base[w] @ v.fit(base[u], target, 125))
            beta = v.fit(supply[u], target, 125)
            pred["measure"][w] = expit(supply[w] @ beta)
            pred["impute"][w] = expit(supply[w, :-1] @ beta[:-1] + imp[w] * beta[-1])
            pred["knee"][w] = expit(full[w] @ v.fit(full[u], target, 125))
    return result


def early_setup(z, x):
    t = z["t"]
    a, j = np.where(t["live"])
    hp = future(t)
    ok = (hp[:, :, 1] > 0) & (hp[:, :, 1] < hp[:, :, 0])
    assert ok[x["a"], x["j"]].all()
    y = np.zeros_like(ok)
    y[x["a"], x["j"]] = x["target"]["firstkill"]
    pos = t["pos"][a, j, 3]
    rival = (np.arange(10) // 5 != j[:, None] // 5) & t["live"][a]
    fwd = t["geom"][a, 3, j]
    inb = t["geom"][a, 3, :, j]

    def mx(mat, k):
        return (mat[:, :, k] * rival).max(1)

    mates = (np.arange(10) // 5 == j[:, None] // 5) & t["live"][a]
    side = t["order"][a, j] < 5
    old = hp[a, j, 0] / 100
    known = np.c_[
        side,
        z["clock"][a],
        rival.sum(1),
        mates.sum(1),
        pos[:, 6],
        pos[:, 7],
        pos[:, 14],
        old,
        old <= 0.30,
        j == t["hero"][a],
        j == t["threat"][a],
        mx(fwd, 0),
        mx(fwd, 6),
        mx(inb, 6),
        mx(inb, 3),
        t["signal"][a, j, 2:4, 0].max(1),
    ]
    return dict(a=a, j=j, r=z["r"][a], d=z["d"], old=old, residual=hp[a, j, 1] / 100, ok=ok[a, j], y=y[a, j], raw=known)


def early_study(z, data, s):
    a, j, y = data["a"], data["j"], data["y"]
    with np.load(path(s, "race")) as f:
        np.testing.assert_array_equal(f["e"], z["t"]["e"])
        w = f["wound"][a, j].astype(float)
        expected = data["old"] * (1 - f["cost"][a, j] / w.clip(1.0e-8)).clip(0, 1)
    out = {k: np.full(len(y), np.nan) for k in ["rate", "context", "mean", "knot"]}
    raw = data["raw"]

    def knot(h):
        return np.c_[h, h <= 0.30, (0.30 - h).clip(0)]

    true = knot(data["residual"])
    projected = knot(expected)
    for tr, te in zip(*v.splits(z["d"], z["t"], s), strict=True):
        u, b = tr[a], te[a]
        valid = u & data["ok"]
        assert not (b & valid).any()
        mu = raw[valid].mean(0)
        sd = raw[valid].std(0).clip(0.05)

        def design(m, mu=mu, sd=sd):
            return v.intercept(((raw[m] - mu) / sd).clip(-5, 5))

        mat, held = design(valid), design(b)
        target = y[valid].astype(float)
        out["rate"][b] = w[b] * target.mean()
        out["context"][b] = w[b] * expit(held @ v.fit(mat, target, 125))
        center = true[valid].mean(0)
        scale = true[valid].std(0).clip(0.05)
        actual = (true[valid] - center) / scale
        infer = (projected[b] - center) / scale
        for key, cols in [("mean", 1), ("knot", 3)]:
            beta = v.fit(np.c_[mat, actual[:, :cols]], target, 125)
            out[key][b] = w[b] * expit(np.c_[held, infer[:, :cols]] @ beta)
    assert all(np.isfinite(p).all() for p in out.values())
    return out


def emit(rows, x, i, y, a, p, s, name, task, ref, key):
    stat = boot(x, i)
    base = (a - y) ** 2
    err = (p - y) ** 2
    rows.append(
        dict(
            split=s,
            scope=name,
            task=task,
            model=key,
            ref=ref,
            n=len(i),
            rounds=np.unique(x["r"][i]).size,
            brier=err.mean(),
            baseline=base.mean(),
            obs=y.mean(),
            mean=p.mean(),
            prior=a.mean(),
            **stat(base - err),
        )
    )


def main():
    z = v.setup()
    x = samples(z)
    n = len(x["a"])
    x["target"]["buffered"] = x["target"]["firstkill"] & (x["gap"] >= 32)
    ev, _, killer, _ = events(z["d"], z["t"])
    # Retrospective description only: never use actual killer to predict.
    hurt = ev[(ev[:, 2] >= 0) & (ev[:, 3] >= 0) & (ev[:, 5] == 0) & (ev[:, 4] == 1) & (ev[:, 6] > 0)]
    code = np.sort((hurt[:, 0].astype(np.int64) * 100 + hurt[:, 2] * 10 + hurt[:, 3]) * 10**8 + hurt[:, 1])
    idx = (x["r"] * 100 + killer[x["r"], x["who"]] * 10 + x["who"]) * 10**8 + x["tick"]
    novel = code.searchsorted(idx, side="right") == code.searchsorted(idx - 128, side="right")
    allrows = np.arange(n)
    scopes = dict(
        all=allrows,
        first=v.first(x["r"], x["tick"], -allrows),
        low=np.where(x["hp"] <= 0.3)[0],
        high=np.where(x["hp"] > 0.3)[0],
        exposed=np.where(x["expo"] > 0.5)[0],
        equal=np.where(x["samecount"])[0],
        other_death=np.where(x["drops"] > 0)[0],
        no_death=np.where(x["drops"] == 0)[0],
    )
    early = early_setup(z, x)
    print("injury-time", len(early["a"]), early["ok"].sum(), early["y"].sum(), flush=True)
    rows = []
    for s in SPLIT:
        projected = early_study(z, early, s)
        for key, ref in [("mean", "context"), ("knot", "mean"), ("context", "rate")]:
            emit(
                rows,
                early,
                np.arange(len(early["a"])),
                early["y"],
                projected[ref],
                projected[key],
                s,
                "all",
                "at_impact",
                ref,
                key,
            )
        print(
            "early",
            s,
            [(k, round(float(((val - early["y"]) ** 2).mean()), 7)) for k, val in projected.items()],
            flush=True,
        )
        pred = study(z, x, s)
        for task, table in pred.items():
            for name, g in scopes.items():
                if s != "strict" and name not in ("first", "all"):
                    continue
                idx = g[x["target"]["hit"][g]] if task == "conditional" else g
                y = x["target"][task][idx]
                stat = boot(x, idx)
                for ref, key in [
                    ("hidden", "measure"),
                    ("measure", "knee"),
                    ("impute", "measure"),
                    ("hidden", "impute"),
                ]:
                    if name not in ("all", "first") and key != "measure":
                        continue
                    a, p = table[ref][idx], table[key][idx]
                    assert np.isfinite(a + p).all()
                    base = (a - y) ** 2
                    err = (p - y) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=name,
                            task=task,
                            model=key,
                            ref=ref,
                            n=len(idx),
                            rounds=np.unique(x["r"][idx]).size,
                            brier=err.mean(),
                            baseline=base.mean(),
                            obs=y.mean(),
                            mean=p.mean(),
                            prior=a.mean(),
                            **stat(base - err),
                        )
                    )
        for alert, threshold, name in [("firstkill", 0.40, "first_call_40"), ("buffered", 0.15, "first_call_15")]:
            signal = pred[alert]["knee"]
            choose = np.where(signal >= threshold)[0]
            if len(choose):
                hits = choose[v.first(x["r"][choose], x["tick"][choose], signal[choose])]
                true = x["target"][alert][hits]
                emit(rows, x, hits, true, pred[alert]["hidden"][hits], signal[hits], s, name, alert, "hidden", "knee")
                rows[-1].update(
                    correct=true.sum(),
                    lead32=(true & (x["gap"][hits] >= 32)).sum(),
                    lead64=(true & (x["gap"][hits] >= 64)).sum(),
                    novel=(true & novel[hits]).sum(),
                    early=(x["gap"][hits] < 32).sum(),
                )
                print("alerts", s, alert, len(hits), true.sum(), signal[hits].mean(), flush=True)
        print(
            s,
            [(k, round(float(np.nanmean((v["measure"] - x["target"][k]) ** 2)), 6)) for k, v in pred.items()],
            flush=True,
        )
        if s == "strict":
            for key in ["win", "death"]:
                tab = pred[key]
                k = np.argmax(abs(tab["measure"] - tab["hidden"]))
                print(
                    key,
                    k,
                    x["d"].iloc[x["r"][k]][["series", "demo", "round"]],
                    x["tick"][k],
                    x["who"][k],
                    x["old"][k],
                    x["hp"][k],
                    x["gap"][k],
                    x["dt"][k],
                    x["target"]["win"][k],
                    {j: [round(float(a[t][k]), 4) for t in ("hidden", "measure")] for j, a in pred.items()},
                    flush=True,
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "hiddenitevalue.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all' and model=='measure' and ref=='hidden'").to_string(index=False))


if __name__ == "__main__":
    main()
