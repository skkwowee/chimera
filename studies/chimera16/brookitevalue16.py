"""Brookite. Is the choice of wounded player obscuring the team battle?

Fixed primary: Board versus Tanzanite Field, strict win Brier on first
eligible +128 decision per round. Several players can be hurt at the
same instant and give inconsistent team odds from separate views.
Price one T win per distinct round and tick. All living players enter
together with inventory, objective, side strength, simultaneous aim,
and the change in the value of buys since freeze. Fit once per clock.
Score first, breaking original wounded-slot ties by row order so Field
is unchanged. Pool averages its predictions at exactly the same tick
after converting to T. Repeated weights Board by wounded rows instead.
FirstFit uses only initial clocks. The all metric retains original
player weights. Every predictor uses only prefix information.

Stock sees current state and exact Tanzanite team inventory totals.
Cross adds mutual threats using facing, ammo, health, exposure, other
live support and recent HP changes. Board adds pre-round material and
the distinction between the lineup that bought the gear and who
remains equipped now. A gain in equipment value need not be an item
pickup. Peer cycles freeze assignments among all five team members
including the fallen, keeping side sums fixed. Stale uses angles from
half a second earlier at the same current positions. Uneven means the
freeze equipment difference is at least 5000. No claim about strategy,
perception, individual skill or causal value. Estimates are spectator
only, development only. Half is a 50:50 blend of Board and Pool.

Secondary after examining transfer: Quiet omits the angles but keeps
the same health and ammunition changes. Old and Cycle replace only
the Cross orientations by earlier or cyclically reassigned angles
among living players on the same team. Cover asks how freely actors
can aim at targets without other rivals having lines on them.
Switch uses Cross on uneven buys and Pool elsewhere. Smooth averages
Cross and Pool on even buys, keeping Cross on uneven buys.
EvenMix always averages Cross and Pool. SmoothOld, SmoothQuiet and
SmoothCycle change only the Cross half or full component. Drop3
removes the three largest series contributions to the gain for a
sensitivity check, without refitting. These two rules were suggested by the
results and require independent confirmation. Log is the change in
natural-log loss, positive for lower loss. Refit four overlapping panels, paired series
bootstrap at fixed predictions. No held score is used for fitting.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from salalbank16 import degrees, frame, geometry
from scipy.special import expit
from tanzanitevalue16 import OUT, SPLIT, boot, setup, v


def board(z, x):
    t = z["t"]
    key = np.c_[x["r"], x["tick"]]
    _, u, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    a = x["a"][u]
    r = x["r"][u]
    n = len(r)
    row = np.arange(n)
    sign = 2.0 * (x["who"] < 5) - 1
    win = z["d"].win.to_numpy(float)[r]
    np.testing.assert_array_equal(win[inv], np.where(sign > 0, x["target"]["win"], 1 - x["target"]["win"]))
    team = {k: val * sign[:, None] for k, val in x["blocks"].items()}
    for k in ["objective", "field", "freeze"]:
        np.testing.assert_allclose(team[k], team[k][u][inv], atol=1e-6)
    with np.load(OUT / "refugegrid-local.npz") as f:
        work = f["x"][t["e"][a]]
        prior, lag, cur = [work[:, f["off"].searchsorted(k)] for k in (0, 96, 128)]
    np.testing.assert_array_equal(cur[inv, x["who"], 5] / 100, x["hp"])
    clock = z["clock"][a] + 2
    g = geometry(z["d"], cur[:, None], r, clock[:, None])[:, 0]
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0].astype(float)
    hp, armor, cost = cur[:, :, 5:8].transpose(2, 0, 1)
    active = hp > 0
    hp = hp / 100
    cost = cost / 4500
    ago = prior[:, :, 5] / 100
    start = buy[:, :, 2] / 4500
    rich = buy[:, :, 12:16].sum(2) > 0
    slot = np.arange(10)
    mask = (slot < 5) * 2.0 - 1

    def diff(value):
        return (value * mask).sum(1)

    def count(value):
        return value.reshape(n, 2, 5).sum(2)

    def peak(value):
        a, b = value.reshape(n, 2, 5).max(2).T
        return a - b

    nt, nc = count(active).T
    total = nt + nc
    lead = nt - nc
    material = (0.55 + 0.45 * np.sqrt(hp)) * (0.5 + 0.5 * cost.clip(0, 1.5)) * active
    gap = diff(material)
    average = count(active * cost) / count(active)
    late = np.exp(-np.maximum(115 - clock, 0) / 18)
    plant = x["basic"][u, 3]
    assert nt.min() > 0 and nc.min() > 0
    basic = np.c_[
        clock,
        late * (1 - plant),
        plant,
        x["basic"][u, 5],
        nt,
        nc,
        lead,
        lead / total,
        np.tanh(lead),
        np.minimum(nt, nc),
        diff(hp),
        diff(active * armor),
        diff(active * cost),
        diff(active * (cost >= 0.67)),
        diff(active * (hp <= 0.3)),
        gap,
        gap / total,
        np.tanh(gap),
        average,
        late * lead,
        lead * average.min(1),
        lead * np.minimum(nt, nc),
        lead * plant,
    ]
    bought = np.c_[team["field"][u], team["objective"][u]]

    def path(gear, premium):
        residual = (cost - gear) * active
        return np.c_[
            diff(gear),
            diff(premium),
            diff(buy[:, :, 3] / 5000),
            diff(gear * active),
            diff(premium * active),
            diff((gear < 0.5) * active),
            diff(gear * (1 - hp)),
            diff(premium * hp),
            diff(residual.clip(0)),
            peak(residual.clip(0)),
            diff(residual.clip(max=0)),
            lead * abs(diff(gear)),
            gap * abs(diff(gear)),
            diff(gear) * (lead == 0),
        ]

    wrong = (slot // 5) * 5 + (slot + 1) % 5
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0)
    opposite = slot[:, None] // 5 != slot[None, :] // 5

    def fight(angles):
        trial = cur.copy()
        trial[:, :, 3:5] = angles
        view = (
            frame(trial, trial[:, :, 10] > 0)[1]
            & (g[:, :, :, 1] > 0)
            & (g[:, :, :, 2] == 0)
            & (trial[:, :, 14, None] <= 0)
            & opposite
        )
        aim = np.exp(-degrees(trial) / 15) * view
        force = aim * (0.25 + 0.75 * ready[:, :, None])
        inbound = force.max(1)
        outgoing = force.max(2)
        weakness = 1 - hp
        danger = inbound * (1 - outgoing)
        vulnerable = (force > 0.2).sum(1)
        hurt = active & (hp < ago)
        return np.c_[
            diff(hp - ago),
            diff((ago > 0) & ~active),
            diff(hurt),
            diff(active * ready),
            diff(view.any(1)),
            diff(inbound),
            peak(inbound),
            diff(outgoing),
            peak(outgoing),
            diff(danger),
            peak(danger),
            diff(weakness * inbound),
            diff(vulnerable >= 2),
            diff(danger * cost),
            diff(outgoing * cost),
            diff(hurt * inbound),
        ]

    def mutual():
        aligned = g[:, :, :, 6] * opposite * (0.25 + 0.75 * ready[:, :, None])
        reply = aligned.transpose(0, 2, 1)
        # Aims on one player by other teammates make disengagement harder.
        remaining = (reply.sum(2)[:, :, None] - reply).clip(0, 1)
        free = aligned * (1 - remaining)
        solo = free * (1 - reply)
        wounded = (hp < ago) & active
        return np.c_[
            diff(free.max(2)),
            diff(solo.max(2)),
            peak(solo.max(2)),
            diff((free * cost[:, None, :]).max(2)),
            diff((free * (1 - hp[:, None, :])).max(2)),
            diff((free * wounded[:, None, :]).max(2)),
            diff(free.max(2) * wounded),
            diff(free.max(2) * cost),
        ]

    spin = rotate(active)
    print("distinct", n, "clocks vs", len(inv), flush=True)
    return dict(
        cycle=fight(cur[row[:, None], spin, 3:5]),
        mutual=mutual(),
        basic=basic,
        inventory=bought,
        path=path(start, rich),
        peer=path(start[:, wrong], rich[:, wrong]),
        live=fight(cur[:, :, 3:5]),
        lag=fight(lag[:, :, 3:5]),
        uneven=abs(diff(start)) >= 5000 / 4500,
        start=diff(start),
        gap=gap,
        y=win,
        sign=sign,
        inv=inv,
        u=u,
        first=np.unique(r, return_index=True)[1],
    )


def run(z, x, b, s):
    vals = {}
    y = b["y"]
    a = x["a"]
    inv = b["inv"]
    u = b["u"]
    first = np.zeros(len(y), bool)
    first[b["first"]] = True
    for tr, te in zip(*v.splits(z["d"], z["t"], s), strict=True):
        i, j = tr[a], te[a]
        t, q = i[u], j[u]
        assert not (i & j).any()
        np.testing.assert_array_equal(t[inv], i)
        np.testing.assert_array_equal(q[inv], j)
        field = np.c_[
            v.intercept(v.design(x["raw"], i)),
            0.6 * v.design(x["primary"], i),
            0.6 * v.design(x["support"]["preempt"], i),
            0.5 * v.design(x["extras"], i),
            0.45 * v.design(x["blocks"]["objective"], i),
            0.45 * v.design(x["blocks"]["field"], i),
        ]
        base = expit(field[j] @ v.fit(field[i], x["target"]["win"][i], 125))
        vals.setdefault("field", np.zeros(len(i)))[j] = np.where(b["sign"][j] > 0, base, 1 - base)

        def inputs(k, t=t):
            return v.design(b[k], t)

        stock = np.c_[v.intercept(inputs("basic")), 0.55 * inputs("inventory")]
        close = np.c_[stock, 0.65 * inputs("live")]
        full = np.c_[close, 0.5 * inputs("path")]
        for k, m in dict(
            cover=np.c_[close, 0.45 * inputs("mutual")],
            cycle=np.c_[stock, 0.65 * inputs("cycle")],
            quiet=close[:, :-12],
            old=np.c_[stock, 0.65 * inputs("lag")],
            stock=stock,
            cross=close,
            board=full,
            peer=np.c_[close, 0.5 * inputs("peer")],
            stale=np.c_[stock, 0.65 * inputs("lag"), 0.5 * inputs("path")],
            repeated=full,
            first_fit=full,
        ).items():
            ids = inv[i] if k == "repeated" else t & first if k == "first_fit" else t
            beta = v.fit(m[ids], y[ids], 125)
            vals.setdefault(k, np.zeros(len(i)))[j] = expit(m[inv[j]] @ beta)
    pool = np.bincount(inv, vals["field"]) / np.bincount(inv)
    vals["pool"] = pool[inv]
    vals["half"] = 0.5 * (vals["board"] + vals["pool"])
    vals["switch"] = np.where(b["uneven"][inv], vals["cross"], pool[inv])
    vals["smooth"] = 0.5 * (vals["switch"] + vals["cross"])
    vals["evenmix"] = 0.5 * (vals["cross"] + pool[inv])
    for key in ["old", "quiet", "cycle"]:
        vals["smooth_" + key] = np.where(b["uneven"][inv], vals[key], 0.5 * (vals[key] + pool[inv]))
    return vals


def main():
    assert (OUT / "tanzanitevalue-derived-local.npz").is_file()
    z, x = setup()
    b = board(z, x)
    ix = np.arange(len(x["r"]))
    inv = b["inv"]
    y = b["y"][inv]
    first = v.first(x["r"], x["tick"], -ix)
    np.testing.assert_array_equal(first, b["u"][b["first"]])
    uneven = b["uneven"][inv]
    shared = np.bincount(inv)[inv] > 1
    groups = dict(
        first=first,
        all=ix,
        clock=b["u"],
        early_uneven=first[uneven[first]],
        early_even=first[~uneven[first]],
        early_shared=first[shared[first]],
        early_single=first[~shared[first]],
        late=ix[z["clock"][x["a"]] >= 65],
    )
    results = []
    for s in SPLIT:
        pred = run(z, x, b, s)
        spread = abs(pred["field"] - pred["pool"])
        for name, i in groups.items():
            if s != "strict" and name not in ("first", "all", "early_uneven"):
                continue
            ci = boot(x, i)
            series = pd.factorize(x["d"].series.to_numpy()[x["r"][i]])[0]
            for key, ref in [
                ("board", k) for k in ("field", "pool", "stock", "cross", "peer", "stale", "repeated", "first_fit")
            ] + [
                ("cross", "stock"),
                ("pool", "field"),
                ("half", "field"),
                ("cross", "quiet"),
                ("cross", "old"),
                ("cross", "cycle"),
                ("cross", "field"),
                ("cover", "cross"),
                ("switch", "field"),
                ("smooth", "field"),
                ("smooth", "cross"),
                ("smooth", "pool"),
                ("smooth", "evenmix"),
                ("smooth", "smooth_cycle"),
                ("smooth", "smooth_quiet"),
                ("smooth", "smooth_old"),
            ]:
                p = pred[key][i]
                q = pred[ref][i]
                e = (p - y[i]) ** 2
                base = (q - y[i]) ** 2
                px = np.where(y[i] > 0, p, 1 - p)
                qx = np.where(y[i] > 0, q, 1 - q)
                log = (np.log(px.clip(1e-9)) - np.log(qx.clip(1e-9))).mean()
                selected = np.argsort(np.bincount(series, base - e))[-3:]
                trimmed = (base - e)[~np.isin(series, selected)].mean()
                results.append(
                    dict(
                        log=log,
                        drop3=trimmed,
                        split=s,
                        scope=name,
                        model=key,
                        ref=ref,
                        n=len(i),
                        rounds=np.unique(x["r"][i]).size,
                        score=e.mean(),
                        base=base.mean(),
                        obs=y[i].mean(),
                        mean=p.mean(),
                        disagreement=spread[i].mean(),
                        **ci(base - e),
                    )
                )
        print(s, [round(float(w["gain"]), 6) for w in results if w["split"] == s and w["scope"] == "first"], flush=True)
        if s == "strict":
            for k in [
                (pred["smooth"] - pred["smooth_cycle"]) * (y * 2 - 1),
                np.abs(pred["cross"] - pred["cycle"]),
                np.abs(pred["board"] - pred["cross"]),
                spread,
                abs(pred["board"] - pred["field"]),
            ]:
                j = first[k[first].argmax()]
                print(
                    "example",
                    x["d"].iloc[x["r"][j]][["series", "demo", "round"]].to_dict(),
                    x["tick"][j],
                    b["start"][inv[j]],
                    b["gap"][inv[j]],
                    x["who"][inv == inv[j]],
                    y[j],
                    {k: round(float(p[j]), 3) for k, p in pred.items()},
                    pred["field"][inv == inv[j]],
                    flush=True,
                )
    pd.DataFrame(results).to_csv(OUT / "brookitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
