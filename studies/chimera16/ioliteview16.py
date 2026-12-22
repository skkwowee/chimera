"""Iolite. Will a quiet survivor be hit before getting a good look?

All Monazite development pauses, 32 ticks after a gun death, a living
nonkiller with live teammate and enemy, no own gunfire or opposing
firearm HP exchange in the update, no estimated personal enemy screen at
kill or pause. Forecast next 96 ticks. Primary: first unique gun HP is
incoming before any listener gunshot, and the damaging rival has not
been on the listener's estimated screen at any sample from pause through
16 ticks before impact. A 16-tick interval is a descriptive review
threshold, not a mandatory human reaction time. Ties, no action, earlier
end and ambiguous hits are negatives. Separate targets: never visible
at any sampled tick strictly before hit, 32/64 ticks of warning, and
over 45 degrees outside the horizontal aim at last pre-hit sample.

Use only friendly telemetry and anonymous cue estimates, including
possible first-quarter and second-quarter steps/gunshots in coarse
bearing groups. The radii 1100/2000 units and exclusion of an audible
same-type friendly cue in the same 8-tick bin approximate information,
not actual hearing. No acoustic obstruction model. Ignore opportunity
to see between 8Hz samples. Future geometry, opponent identities and
did-the-source-hit flags are labels only. The diagnostic of an earlier
sampled sight uses static geometry, aim, scope, flash and estimated smoke.

Test the timing of aligned vs unchecked reports controlling motion,
stance and report counts. For each emission measure the angle at
forecast to its original world bearing and whether any sampled heading
from the report onward was within 25 degrees. Earlier measures same
bearings against earlier pose history. Wrong uses another living
teammate's estimated reports relative to the listener's headings.
Refit by teams/event/map (strict), teams/event, map only. Conditional
coefficients fit only on training examples. Evaluate on all clocks,
including early failures and repeated overlapping forecasts. Series
bootstrap fixes fits. First calls per round, earliest threshold crossing
then highest score. Positive gain reduces Brier except calls compare
observed minus predicted frequency. Slots one-based in printed examples.

Exploratory decomposition: estimate any opposing gun HP exchange,
then estimate the probability that it precedes firing and has little
sampled sight. Conditional model fit only on training contacts. The
product and fixed-contact or fixed-conversion comparisons score ALL
held player clocks. Diagnostics conditional on realized future contact
are not alerts. Signed gains in product rows favor the full product.
Near means at least one report within 25 degrees of current yaw in
the indicated channel. Away means all reports outside 60 degrees.
These descriptive groups can overlap between channels. Unchecked is
not established lack of awareness. Contact alerts include exchanges in either direction. Source is the
count where a late- or early-seen incoming attacker emitted any proxy,
not a count of actual hearings. Clean means both hit and personal shot
at least 64 ticks away (or no shot). No time lead means at least one
tick to event. Ready requires estimated sight at least 16 ticks before
incoming damage; urgent is strictly less than 32 ticks from forecast.
Incoming is the union of ready and late. Died means late plus any
subsequent death within the horizon, not necessarily to that attacker.
"""

import numpy as np
import pandas as pd
from allaniteview16 import tracks
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT
from monaziteview16 import features, sample
from rotateroute16 import bootstrap
from salalbank16 import geometry
from varisciteview16 import ridge


def labels(d, t, y, x, e):
    a = np.flatnonzero((y["role"] == 0) & (y["lag"] < y["fire"]))
    i = t["i"][a]
    k = y["who"][a]
    lag = y["lag"][a]
    # All possible sight tests strictly before the first hit.
    q, b = np.where(np.arange(0, 96, 8)[None, :] < lag[:, None])
    s = b * 8
    poses = x[e[a[q]], 7 + b]
    view = geometry(d, poses[:, None], t["r"][a[q]], t["seconds"][a[q], None] + s[:, None] / 64)[:, 0]
    where = np.arange(len(q))
    seen = view[where, i[q], k[q], 3] > 0
    firsttime = np.full(len(a), 999)
    np.minimum.at(firsttime, q[seen], s[seen])
    assert (firsttime > 0).all()
    j = x[e[a], 7 + (lag - 1) // 8]
    actor = j[np.arange(len(a)), i]
    rival = j[np.arange(len(a)), k]
    v = rival[:, :3] - actor[:, :3]
    err = np.abs((np.rad2deg(np.arctan2(v[:, 1], v[:, 0])) - actor[:, 3] + 180) % 360 - 180)
    incoming = np.zeros(len(e), bool)
    incoming[a] = True
    warning = np.full(len(e), -1)
    warning[a] = np.where(firsttime < 999, lag - firsttime, 0)
    wrong = np.zeros(len(e), bool)
    wrong[a] = err >= 45
    y["warning"] = warning
    y["wrongway"] = wrong
    source = np.zeros(len(e), bool)
    source[a] = y["source"][a, k].any(1)
    y["report"] = source
    late = incoming & (warning < 16)
    return dict(
        late=late,
        urgent=late & (y["lag"] < 32),
        half=late & (y["lag"] >= 32),
        long=late & (y["lag"] >= 64),
        never=warning == 0,
        off=wrong,
        incoming=incoming,
        ready=incoming & (warning >= 16),
        died=late & y["death"],
        contact=y["lag"] > 0,
        fired=(y["lag"] > 0) & (y["fire"] <= y["lag"]),
    )


def sound(t, x, e, ev):
    n = len(e)
    report = np.zeros((n, 3, 2, 2, 6), np.float32)
    start, end = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    _, first, counts = np.unique(e, return_index=True, return_counts=True)
    assert np.all(np.diff(e) >= 0)
    for a, count in zip(first, counts, strict=True):
        _, clock, s, _, gun, kind, _ = ev[start[a] : end[a]].T
        dt = clock - t["tick"][a] + 32
        pick = (dt > 0) & (dt <= 32) & (s >= 0) & (((kind == 2) & (gun == 1)) | (kind == 3))
        if not pick.any():
            continue
        p = x[e[a]]
        emit = s[pick]
        tau = dt[pick]
        chan = (kind[pick] == 2).astype(int)
        binid = (tau - 1) // 8
        cell = chan * 4 + binid
        idx = 3 + tau // 8
        w = (tau % 8)[:, None, None] / 8
        loc = p[idx, :, :3] * (1 - w) + p[np.minimum(idx + 1, 7), :, :3] * w
        v = loc[np.arange(len(emit)), emit, None] - loc
        live = np.arange(10)[None, :]
        close = (emit[:, None] != live) & (norm(v) <= np.where(chan, 2000, 1100)[:, None])
        ally = live // 5 == emit[:, None] // 5
        sel = cell[:, None] * 10 + live
        ok = close & ~(np.bincount(sel[close & ally], minlength=80) > 0)[sel]
        rows = np.arange(a, a + count)
        me = t["i"][rows]
        for m, receiver in enumerate([me, me, t["peer"][rows]]):
            q, h = np.nonzero(ok[:, receiver])
            if not len(q):
                continue
            rays = v[q, receiver[h]]
            bearing = np.degrees(np.arctan2(rays[:, 1], rays[:, 0]))
            frames = np.arange(4) + (4 if m != 1 else 0)
            angles = p[frames[None, :], me[h, None], 3]
            offset = np.abs((bearing[:, None] - angles + 180) % 360 - 180)
            now = offset[:, -1]
            best = np.where(np.arange(4)[None, :] >= binid[q, None], offset, 999).min(1)
            active = best <= 25
            features0 = np.stack([now <= 25, now <= 60, now > 60, active, active & (now > 45), best > 60], axis=1)
            np.maximum.at(report[:, m], (rows[h], chan[q], binid[q] // 2), features0)
    np.testing.assert_array_equal(report[:, 0].any((2, 3)), t["own_signal"].any((2, 3)))
    return report


def design(t, report):
    unsigned = features(t)["counts"]
    n = len(unsigned)
    own = report[:, 0]

    def augment(v):
        return np.c_[unsigned, v.reshape(n, -1)]

    return dict(
        counts=unsigned,
        full=augment(own),
        wrong=augment(report[:, 2]),
        earlier=augment(report[:, 1]),
        gun=augment(own[:, 1]),
        step=augment(own[:, 0]),
        early=augment(own[:, :, :1]),
        recent=augment(own[:, :, 1:]),
        facing=augment(own[..., :3]),
        coarse=features(t)["full"],
    )


def fit(d, t, y, forms):
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    scores = {key: {} for key in folds}
    truth = np.column_stack(list(y.values())).astype(float)
    for key, x in forms.items():
        direct = ridge(x, truth, r >= 0, g, folds, 120, True)
        for split, p in direct.items():
            scores[split][key] = p.clip(0, 1)
        if key in ("counts", "full", "earlier", "wrong", "facing", "step", "gun"):
            conditional = ridge(x, truth, y["contact"], g, folds, 65, True)
            j = list(y).index("contact")
            for split, p in conditional.items():
                scores[split]["cond_" + key] = p.clip(0, 1)
                scores[split]["chain_" + key] = p.clip(0, 1) * scores[split][key][:, j, None]
    return scores


def evaluate(d, t, y, target, scores, rows):
    r = t["r"]
    scope = dict(
        all=r >= 0,
        loss=~t["same"],
        no_team=~t["team_screen"],
        unseen=~t["interim"],
        step_only=t["own_signal"][:, 0].any((1, 2)) & ~t["own_signal"][:, 1].any((1, 2)),
        gun=t["own_signal"][:, 1].any((1, 2)),
    )
    for split, forms in scores.items():
        for group, ok in scope.items():
            if split != "strict" and group != "all":
                continue
            ci = bootstrap(d, r[ok])
            for k, (label, outcome) in enumerate(target.items()):
                if group != "all" and label != "late":
                    continue
                for ref, p in forms.items():
                    if (
                        ref.startswith(("chain_", "cond_"))
                        or ref == "full"
                        or (
                            (label != "late" or group != "all" or split != "strict")
                            and ref not in ("counts", "facing", "wrong")
                        )
                    ):
                        continue
                    a = (forms["full"][ok, k] - outcome[ok]) ** 2
                    b = (p[ok, k] - outcome[ok]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=group,
                            task=label,
                            ref=ref,
                            n=ok.sum(),
                            events=outcome[ok].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def decomposition(d, t, target, scores, report, rows):
    r = t["r"]
    j = list(target).index("contact")
    for split, pred in scores.items():
        for scope, ok in dict(product=r >= 0, given=target["contact"]).items():
            ci = bootstrap(d, r[ok])
            for k, (label, y) in enumerate(target.items()):
                if label not in ("late", "incoming", "half", "off", "long", "fired"):
                    continue
                prefix = "chain_" if scope == "product" else "cond_"
                a = (pred[prefix + "full"][ok, k] - y[ok]) ** 2
                others = {
                    key: pred[prefix + key][:, k] for key in ["counts", "wrong", "earlier", "step", "gun", "facing"]
                }
                if scope == "product":
                    others.update(
                        direct=pred["full"][:, k],
                        unsigned_direct=pred["counts"][:, k],
                        fixed_contact=pred["full"][:, j] * pred["cond_counts"][:, k],
                        fixed_conversion=pred["counts"][:, j] * pred["cond_full"][:, k],
                    )
                for ref, p in others.items():
                    if label != "late" and ref not in ("counts", "direct"):
                        continue
                    b = (p[ok] - y[ok]) ** 2
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=label,
                            ref=ref,
                            n=ok.sum(),
                            events=y[ok].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )
    for c, channel in enumerate(["step", "gun"]):
        active = report[:, 0, c]
        for name, mask in dict(near=active[:, :, 0].any(1), away=active.any((1, 2)) & ~active[:, :, 1].any(1)).items():
            contact = target["contact"] & mask
            for label in ["contact", "late", "incoming", "fired", "died"]:
                rows.append(
                    dict(
                        split="raw",
                        scope=name,
                        ref=channel,
                        task=label,
                        n=mask.sum(),
                        events=target[label][mask].sum(),
                        rate=target[label][mask].mean(),
                        given=target[label][contact].mean(),
                    )
                )


def alerts(d, t, y, target, scores, rows):
    r = t["r"]
    for model in ["full", "counts", "chain_full", "chain_counts"]:
        for k, (task, truth) in enumerate(target.items()):
            if task not in ("late", "half", "off", "incoming", "contact"):
                continue
            p = scores[model][:, k]
            for cut in [0.2, 0.3, 0.4] if task == "contact" else [0.04, 0.06, 0.10, 0.15]:
                a = first(r, t["tick"], p, p >= cut)
                if len(a) < 10:
                    continue
                h = a[truth[a]]
                miss = a[~truth[a]]
                rows.append(
                    dict(
                        split="calls",
                        scope=model,
                        task=task,
                        cut=cut,
                        n=len(a),
                        events=len(h),
                        rounds=len(np.unique(r)),
                        pred=p[a].mean(),
                        rate=truth[a].mean(),
                        late=(y["lag"][h] >= 64).sum(),
                        median=np.median(y["lag"][h]) / 64 if len(h) else np.nan,
                        source=y["report"][h].sum(),
                        clean=((y["lag"][h] >= 64) & (y["fire"][h] >= 64)).sum(),
                        caught=target["late"][h].sum(),
                        fired=target["fired"][h].sum(),
                        wrongway=y["wrongway"][h].sum(),
                        dead=y["death"][h].sum(),
                        **bootstrap(d, r[a])(truth[a].astype(float) - p[a]),
                    )
                )
                if (model == "full" and task in ("late", "off") and cut == 0.04) or (
                    model == "chain_full" and task == "late" and cut == 0.10
                ):
                    control = scores["counts"][:, k]
                    for group in [h[y["lag"][h] >= 64], h, miss]:
                        if not len(group):
                            continue
                        j = group[(p - control)[group].argmax()]
                        g = d.iloc[r[j]]
                        print(
                            model,
                            task,
                            g.pair,
                            g["map"],
                            g["round"],
                            r[j],
                            t["tick"][j],
                            t["i"][j] + 1,
                            y["who"][j] + 1,
                            round(p[j], 4),
                            round(control[j], 4),
                            "hit",
                            truth[j],
                            "warning",
                            y["warning"][j],
                            "lag",
                            y["lag"][j],
                            "shot",
                            y["fire"][j],
                            "dead",
                            y["death"][j],
                            "off",
                            y["wrongway"][j],
                            "cue",
                            y["report"][j],
                            flush=True,
                        )


def main():
    d, t, y = sample()
    grid, ev = load()
    idx = {(r, c): j for j, (r, c) in enumerate(zip(grid["r"], grid["tick"], strict=True))}
    e = np.array([idx[k] for k in zip(t["r"], t["tick"] - 32, strict=True)])
    x = tracks(grid)
    target = labels(d, t, y, x, e)
    print({k: int(v.sum()) for k, v in target.items()}, flush=True)
    report = sound(t, x, e, ev)
    forms = design(t, report)
    print("features", len(forms), flush=True)
    scores = fit(d, t, target, forms)
    rows = []
    evaluate(d, t, y, target, scores, rows)
    decomposition(d, t, target, scores, report, rows)
    alerts(d, t, y, target, scores["strict"], rows)
    pd.DataFrame(rows).to_csv(OUT / "ioliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
