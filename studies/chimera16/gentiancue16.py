"""Gentian. Do gun and injury cues add beyond watching the same lane?

Foxglove development cohort. Forecast at +32 ticks from a Camellia
firearm kill. Among the closest surviving opposing pair A and E,
take A's nearest living teammate B if B has been quiet (no recorded
firearm discharge) from the kill through this update. Both directions
qualify independently. No conditioning on future duration or contact.

Primary comparison: strict held Brier of B firing in the next second,
Bracket vs Lane. Lane combines Foxglove Action with visibility history
for A, B and E, shared lines and current cross-aim. Action includes
A's gunfire count, HP exchange flags, current B view of A, B's readiness
and exposure. Lane also has first shot and first opposing A-E HP timing,
but not their order. Bracket adds order and interactions with B's view of
A bracketing the first events. Ties have no inferred ordering. All firsts
are strictly after the kill through +32 and may be part of ongoing bursts.
A's first shot need not be at E. Sight sampled every 8 ticks using static
map rays, modeled smoke, scope, camera frustum and flash state. Both ends
of a shooting bin must see A to count as stable sight. No exact knowledge
of what was visible between samples or what players noticed or heard.

Mirror reverses sampled sight times while keeping all events in place.
Peer replaces B by A's second nearest surviving teammate C for extra
visual terms on the same event clocks, or B if unavailable. Match uses
current B view of A crossed with A firing only. Action and Own replicate
Foxglove direct controls. Scores use separate logistic fits per outcome,
training fold scaling and ridge 80 throughout. Strict excludes same event,
map and teams. Map, team and extra development refits overlap. Paired
gain is reference minus model Brier. Series intervals use fixed forecasts
and resample whole series. Forecasts overlap within rounds.

Chain requires B firing within a second and dealing gun damage to E on
that shot tick or within 32 ticks of that first shot. Lost is B dying in
the next 96 ticks. Paired checks restrict to B and C both quiet, same A,
same E and clock, with only one seeing A on both samples bracketing A's
first shot. They compare raw probabilities and differences after subtracting
Lane predictions evaluated at both player slots. C's Lane probability is
a transfer from nearest teammates to runners-up. Role is a sensitivity
fit training on all dual-quiet clocks with B and C as two different rows
and a nearest-rank indicator. On paired rows Near or Far indicates the
teammate with stable sight was B or C. Neither excludes a sampled view
of E by either. Residual rows show observed rate minus each model mean.
Examples relabel teammates as observer and alternate, by stable sight.
Proximity, ongoing fights
and sight can still confound apparent responses. No intent or causal claim.
"""

import numpy as np
import pandas as pd
from foxglovecue16 import OUT, cohort, design, messages, stats
from salalbank16 import geometry


def frames(z, x):
    path = OUT / "gentiancue-lines-local.npz"
    if not path.exists():
        idx = np.array([4, 5, 6])
        g = geometry(z["frame"], x[:, idx], np.arange(len(x)), z["seconds"][:, None] + np.array([0.125, 0.25, 0.375]))
        np.savez_compressed(path, kills=z["kills"], g=g)
    with np.load(path) as f, np.load(OUT / "foxglovecue-lines-local.npz") as f2:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        np.testing.assert_array_equal(f2["kills"], z["kills"])
        return np.concatenate((z["geom"][:, 1:2], f["g"], f2["g"][:, None]), axis=1)


def cues(z, t):
    h, a, e, c = (t[k] for k in ("h", "a", "e", "c"))
    with np.load(OUT / "popfire-local.npz") as file:
        events = file["events"]
    lo, hi = np.searchsorted(events[:, 0], [z["r"][h], z["r"][h] + 1])
    raw = np.full((len(h), 4), 999)
    for q, (l, r) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, gun, kind, hp = events[l:r].T
        dt = tick - z["tick"][h[q]]
        now = (dt > 0) & (dt <= 32) & (gun == 1)
        shot = (kind == 2) & now
        hit = (kind == 0) & now & (hp > 0)
        raw[q] = [
            dt[shot & (i == a[q])].min(initial=999),
            dt[hit & (i == a[q]) & (j == e[q])].min(initial=999),
            dt[hit & (i == e[q]) & (j == a[q])].min(initial=999),
            dt[(i == c[q]) & (kind == 2) & (gun == 1) & (dt >= 0) & (dt <= 32)].min(initial=999),
        ]
    np.testing.assert_array_equal(raw[:, 0] < 999, t["fire"][:, 0, 4:].sum(1) > 0)
    np.testing.assert_array_equal(raw[:, 1:3] < 999, t["damage"][:, 0, 2:4] > 0)
    return raw


def factors(z, x, t, g, raw):
    h, a, b, c, e = (t[k] for k in ("h", "a", "b", "c", "e"))
    f, flags = design(z, x, t)
    ba, ca, be, ae, eb, ea = (g[h, :, i, j] for i, j in ((b, a), (c, a), (b, e), (a, e), (e, b), (e, a)))
    s, dealt, took, other = raw.T
    hurt = np.minimum(dealt, took)
    v = ba[:, :, 3].astype(bool)
    w = ca[:, :, 3].astype(bool)
    shared = (ae[:, :, 3] > 0) & (be[:, :, 3] > 0)
    shot = s < 999
    engaged = hurt < 999
    coupled = shot & engaged
    first = coupled & (s < hurt)
    exact = coupled & (s == hurt)
    last = coupled & (s > hurt)
    peer = t["spare"]

    def urgency(lag):
        return (33 - lag).clip(min=0) / 32

    lane = np.c_[
        f["action"],
        v[:, :4].mean(1),
        ba[:, :, 6].max(1),
        be[:, :4, 3].mean(1),
        be[:, :4, 6].max(1),
        ae[:, :4, 3].mean(1),
        ae[:, :4, 6].max(1),
        eb[:, :4, 3].mean(1),
        ea[:, :4, 3].mean(1),
        shared.mean(1),
        shared[:, -1],
        be[:, -1, 6] * ae[:, -1, 6],
        be[:, -1, 6] * eb[:, -1, 6],
        be[:, -1, 3] * ea[:, -1, 6],
        urgency(s),
        urgency(hurt),
        dealt < took,
        took < dealt,
    ]
    ix = np.arange(len(h))

    def stable(view, stamp):
        left = ((stamp - 1) // 8).clip(0, 3)
        return (stamp < 999) & view[ix, left] & view[ix, left + 1]

    def cross(view):
        start = stable(view, s)
        damage = stable(view, hurt)
        return np.c_[
            shot & view[:, -1],
            start,
            damage,
            start & ~be[:, -1, 3].astype(bool),
            first,
            exact,
            last,
            damage & (took <= dealt),
        ]

    fs = dict(
        action=f["action"],
        own=f["own"],
        lane=lane,
        bracket=np.c_[lane, cross(v)],
        mirror=np.c_[lane, cross(v[:, ::-1])],
        peer=np.c_[lane, cross(np.where(peer[:, None], w, v))],
        match=np.c_[lane, shot & v[:, -1]],
    )
    bview = stable(v, s)
    cview = stable(w, s)
    flags = {
        "all": flags["all"],
        "shot": shot,
        "saw_now": flags["attention"],
        "stable": bview,
        "obscured": shot & ~bview,
        "stable_unshared": bview & ~shared.any(1),
        "stable_no_e": bview & ~be[:, :, 3].any(1),
        "stable_shared": bview & shared.any(1),
        "prior": first,
        "same": exact,
        "after": last,
        "hurt_seen": stable(v, hurt),
        "hurt_hidden": engaged & ~stable(v, hurt),
        "either_changed": (stable(v, hurt) != stable(v[:, ::-1], hurt)) | (stable(v, s) != stable(v[:, ::-1], s)),
        "spare": peer,
        "different": peer & shot & (bview != cview),
        "both_quiet": peer & (other == 999),
    }
    np.testing.assert_array_equal(shared[:, -1], (ae[:, -1, 3] > 0) & (be[:, -1, 3] > 0))
    return fs, flags


def role_fit(z, t, f, cv, fc, dual, idx, col):
    """Stack both quiet teammates with a distance-rank flag, fit strict.

    Probe the same discordant sight pairs. Includes all dual-quiet rows
    during training, regardless of early shots, sight or later events.
    """
    from quincecue16 import odds

    both = np.concatenate([f["lane"][dual], fc["lane"]])
    h = t["h"][dual]
    rank = np.arange(len(both)) < len(h)
    design = np.c_[both, rank]
    y = np.r_[t["outcome"][dual, col], cv["outcome"][:, col]] < 999
    p = np.zeros(len(y))
    for tr, te in zip(z["train"]["strict"][:, h], z["test"]["strict"][:, h], strict=True):
        if not te.any():
            continue
        test = np.tile(te, 2)
        p[test] = odds(design, np.tile(tr, 2), test, y)
    order = np.searchsorted(dual, idx)
    np.testing.assert_array_equal(dual[order], idx)
    return p[order], p[len(h) + order]


def pairwise(z, x, t, g, raw, flags):
    # No conditioning on future outcomes. Shadow a B row with a parallel
    # row for C evaluated on the same A-E fight, using the same coefficients.
    q = np.flatnonzero(flags["both_quiet"])
    t2 = {k: t[k][q] for k in ("h", "a", "b", "c", "e", "spare")}
    t2["b"], t2["c"] = t2["c"], t2["b"]
    cv = messages(z, t2)
    np.testing.assert_array_equal(cv["b"], t["c"][q])
    f2, g2 = factors(z, x, cv, g, raw[q])
    ok = flags["different"][q]
    np.testing.assert_array_equal(g2["stable"][ok], ~flags["stable"][q[ok]])
    return q[ok], {k: v[ok] for k, v in cv.items()}, {k: v[ok] for k, v in f2.items()}, (q, cv, f2)


def fit_shadow(z, t, split, y, features, index, other):
    from quincecue16 import expit, logistic, normalize

    h = t["h"]
    train = z["train"][split][:, h]
    held = z["test"][split][:, h]
    keep = held.any(0)
    assert (held.sum(0) <= 1).all() and not (train & held).any()
    pred = {k: np.zeros(len(h)) for k in features}
    twin = {k: np.zeros(len(index)) for k in ("lane", "bracket")}
    matrices = {k: np.concatenate([features[k], other[k]]) if k in twin else features[k] for k in features}
    for tr, te in zip(train, held, strict=True):
        if not te.any():
            continue
        for k, value in matrices.items():
            f = normalize(value, np.flatnonzero(tr))
            fit = f[: len(h)]
            beta = logistic(fit[tr], y[tr], penalty=80)
            pred[k][te] = expit(fit[te] @ beta)
            if k in twin:
                ix = te[index]
                twin[k][ix] = expit(f[len(h) :][ix] @ beta)
    return keep, pred, twin


def compare(z, t, split, task, col, valid, flags, pred, rows):
    d = z["frame"].iloc[t["h"]]
    y = t["outcome"][:, col] < 999
    for key, ref in [("bracket", k) for k in pred if k != "bracket"] + [
        ("lane", "action"),
        ("action", "own"),
        ("match", "lane"),
    ]:
        if key not in pred or ref not in pred:
            continue
        for tag, scope in flags.items():
            if tag != "all" and (
                split != "strict"
                or key != "bracket"
                or not (
                    ref == "lane"
                    or (tag == "either_changed" and ref == "mirror")
                    or (tag in ("spare", "different") and ref == "peer")
                )
            ):
                continue
            q = valid & scope
            if not q.any():
                continue
            actual = y[q]
            p = pred[key][q]
            b = pred[ref][q]
            gain = (actual - b) ** 2 - (actual - p) ** 2
            rows.append(
                dict(
                    task=task,
                    split=split,
                    scope=tag,
                    model=key,
                    ref=ref,
                    n=q.sum(),
                    hits=actual.sum(),
                    rate=actual.mean(),
                    forecast=p.mean(),
                    prior=b.mean(),
                    prior_score=((actual - b) ** 2).mean(),
                    score=((actual - p) ** 2).mean(),
                    gain=gain.mean(),
                    **stats(d.iloc[q], gain),
                )
            )
            if tag == "all" and ref == "lane" and key == "bracket":
                print(
                    task,
                    split,
                    q.sum(),
                    actual.sum(),
                    round(rows[-1]["prior_score"], 7),
                    round(rows[-1]["score"], 7),
                    round(gain.mean(), 7),
                    round(rows[-1]["series_low"], 7),
                    round(rows[-1]["series_high"], 7),
                    flush=True,
                )
    if split != "strict":
        return
    for tag, scope in flags.items():
        if tag in ("all", "both_quiet", "spare"):
            continue
        q = valid & scope
        if not q.any():
            continue
        for key in ("own", "lane", "action"):
            if key not in pred:
                continue
            err = y[q] - pred[key][q]
            rows.append(
                dict(
                    task=task + "_residual",
                    split=split,
                    scope=tag,
                    model=key,
                    n=q.sum(),
                    hits=y[q].sum(),
                    rate=y[q].mean(),
                    forecast=pred[key][q].mean(),
                    gain=err.mean(),
                    **stats(d.iloc[q], err),
                )
            )


def paired(z, t, flags, g, task, col, split, mask, pred, shadow, idx, other, rows):
    d = z["frame"].iloc[t["h"][idx]]
    b = flags["stable"][idx]
    tb = t["outcome"][idx, col]
    tc = other["outcome"][:, col]
    t1 = np.where(b, tb, tc)
    t0 = np.where(b, tc, tb)
    actual = (t1 < 999).astype(float) - (t0 < 999)
    h = t["h"][idx]
    e = t["e"][idx]
    no_line = ~(g[h, :, t["b"][idx], e, 3].any(1) | g[h, :, t["c"][idx], e, 3].any(1))
    for tag, scope in dict(all=mask[idx], near=mask[idx] & b, far=mask[idx] & ~b, neither=mask[idx] & no_line).items():
        if not scope.any() or (split != "strict" and tag != "all"):
            continue
        for key in ["raw", "lane", "bracket"] + (["role"] if split == "strict" else []):
            baseline = np.zeros(len(b)) if key == "raw" else np.where(b, 1, -1) * (pred[key][idx] - shadow[key])
            gap = (actual - baseline)[scope]
            rows.append(
                dict(
                    task=task + "_paired",
                    split=split,
                    model=key,
                    scope=tag,
                    n=scope.sum(),
                    hits=(t1[scope] < 999).sum(),
                    rate=(t1[scope] < 999).mean(),
                    other_hits=(t0[scope] < 999).sum(),
                    other_rate=(t0[scope] < 999).mean(),
                    first=(t1[scope] < t0[scope]).sum(),
                    second=(t1[scope] > t0[scope]).sum(),
                    forecast=baseline[scope].mean(),
                    gain=gap.mean(),
                    **stats(d.iloc[scope], gap),
                )
            )
            if split == "strict" and tag == "all" and key != "bracket":
                print(
                    "pair",
                    task,
                    key,
                    scope.sum(),
                    rows[-1]["hits"],
                    rows[-1]["other_hits"],
                    round(rows[-1]["gain"], 5),
                    round(rows[-1]["series_low"], 5),
                    round(rows[-1]["series_high"], 5),
                    flush=True,
                )


def examples(z, t, raw, flags, idx, other, mask, pred, twin):
    base = flags["stable"][idx]
    b = np.where(base, t["b"][idx], t["c"][idx])
    c = np.where(base, t["c"][idx], t["b"][idx])
    p = np.where(base, pred["bracket"][idx], twin["bracket"])
    pb = np.where(base, pred["lane"][idx], twin["lane"])
    q = np.where(~base, pred["bracket"][idx], twin["bracket"])
    yes = np.where(base[:, None], t["outcome"][idx], other["outcome"])
    no = np.where(~base[:, None], t["outcome"][idx], other["outcome"])
    for label, select in (
        ("cover", (yes[:, 1] < 999) & (no[:, 1] == 999)),
        ("other", (no[:, 1] < 999) & (yes[:, 1] == 999)),
        ("none", (yes[:, 0] == 999) & (no[:, 0] == 999)),
    ):
        ok = np.flatnonzero(select & mask[idx])
        for u in ok[np.argsort(-p[ok])[:3]]:
            j = idx[u]
            k = t["h"][j]
            d = z["frame"].iloc[k]
            print(
                "example",
                label,
                z["r"][k],
                d["map"],
                d["round"],
                z["tick"][k] + 32,
                "A,observer,alternate,E",
                t["a"][j],
                b[u],
                c[u],
                t["e"][j],
                "cue",
                raw[j, :3],
                "observer lane,bracket alternate bracket",
                round(pb[u], 4),
                round(p[u], 4),
                round(q[u], 4),
                "shot hit loss A-death E-death kill",
                yes[u, [0, 1, 4, 5, 6, 7]],
                no[u, [0, 1, 4, 5, 6, 7]],
                flush=True,
            )


def main():
    z, x, c = cohort()
    t = messages(z, c)
    g = frames(z, x)
    raw = cues(z, t)
    f, flags = factors(z, x, t, g, raw)
    idx, other, falt, dual = pairwise(z, x, t, g, raw, flags)
    rows = []
    for split in z["train"]:
        for task, col in [("fire", 0), ("chain", 1), ("lost", 4)]:
            designs = f if split == "strict" else {k: f[k] for k in ("lane", "bracket")}
            if split == "strict" and task != "fire":
                designs = {k: v for k, v in designs.items() if k not in ("own", "action")}
            y = t["outcome"][:, col] < 999
            mask, pred, twin = fit_shadow(z, t, split, y, designs, idx, falt)
            compare(z, t, split, task, col, mask, flags, pred, rows)
            if split == "strict":
                p, twin["role"] = role_fit(z, t, f, dual[1], dual[2], dual[0], idx, col)
                pred["role"] = np.zeros(len(y))
                pred["role"][idx] = p
            paired(z, t, flags, g, task, col, split, mask, pred, twin, idx, other, rows)
            if task == "chain" and split == "strict":
                examples(z, t, raw, flags, idx, other, mask, pred, twin)
    pd.DataFrame(rows).to_csv(OUT / "gentiancue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
