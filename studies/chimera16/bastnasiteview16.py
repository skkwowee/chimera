"""Bastnasite: is a nearby teammate about to open a second facing angle?

Freeze +16 ticks after an opposing gun kill. Reuse Allanite's living,
no new personal firearm damage exchange sample, require a living ally,
and no opposing screen estimated for any friendly at that instant.
Pair killer K with nearest living teammate H. Primary directional outcome:
by +48 both live, facing separation >=60 degrees and widened >=20,
H turns 12..150 degrees. Predict H turn sign or neither. Holding a second
angle is an orientation proxy, not proof of protection, coordination,
perception, or benefit. Demos only. Later positions are labels only.

Simulate approximate anonymous coarse bearings at H and K, using only
poses at or before the forecast, refreshed every 125 ms. K is a control
listener. Both are reoriented to H's compass frame. Drop a channel when
coincident friendly activity would confuse origin. Assume 1100/2000u
step/fire radius, no walls or precise acoustic model. Ignore opponent
identities for prediction. Inspect subsequent possible new visual contact
as a separate label. Use actual emitter ID only to audit this outcome.
Bootstrap development series conditional on fitted models. Pauses can
overlap. The own model adds H post-kill sectors to prior sectors and counts.
Compact uses only lateral sectors for both periods and compares to
counts. Positive Brier changes favor the named model over ref. The
frozen contrast measures whether H alone opens the gap holding K at
the initial heading. Robust requires both actual and frozen widening.
Raw differences are toward minus away. Call rows are observed minus
predicted, first qualifying per round using the indicated threshold.
"""

import numpy as np
import pandas as pd
from allaniteview16 import columns, prep, sector
from camelliaview16 import first
from dahliaview16 import norm
from exactbridge16 import partners
from history16 import OUT
from rotateroute16 import bootstrap
from salalbank16 import geometry
from varisciteview16 import ridge


def wrap(a):
    return (a + 180) % 360 - 180


def data():
    d, t, y = prep()
    _, m = columns(t)
    keep = m["team"] & m["with_peer"]
    t = {k: v[keep] for k, v in t.items()}
    y = {k: v[keep] for k, v in y.items()}
    r = t["r"]
    events = np.load(OUT / "popfire-local.npz")["events"]
    a, b = np.searchsorted(events[:, 0], [r, r + 1])
    n = len(r)
    z = np.arange(n)
    h = t["peer"]
    k = t["i"]
    report = np.zeros((n, 2, 2, 4, 4), bool)
    source = np.zeros((n, 10, 4), bool)
    hp, fire, incoming = np.full((3, n), 999)
    for j in range(n):
        _, tick, i, v, gun, kind, dmg = events[a[j] : b[j]].T
        tau = tick - t["clock"][j]
        shot = (i >= 0) & (gun == 1) & (kind == 2)
        m = (i >= 0) & (tau > -32) & (tau <= 0) & (shot | (kind == 3))
        slot = i[m]
        at = tau[m]
        sound = shot[m].astype(int)
        bins = (at + 31) // 8
        early = t["prior"][j, :, :3]
        mid = t["past"][j, :, :3]
        now = t["now"][j, :, :3]
        frac = ((at % 16) / 16)[:, None, None]
        pos = np.where((at < -16)[:, None, None], early * (1 - frac) + mid * frac, mid * (1 - frac) + now * frac)
        pos[at == 0] = now
        for idx, ear in enumerate([h[j], k[j]]):
            vec = pos[np.arange(len(at)), slot] - pos[:, ear]
            near = (ear != slot) & (norm(vec) <= np.where(sound, 2000, 1100))
            angle = sector(vec, t["now"][j, h[j], 3])
            allied = near & (slot // 5 == ear // 5)
            key = sound * 4 + bins
            block = np.bincount(key[allied], minlength=8) > 0
            ok = near & ~block[key]
            report[j, idx, sound[ok], bins[ok], angle[ok]] = True
            if idx == 0:
                post = ok & (at > -16)
                source[j, slot[post], angle[post]] = True
        later = (tau > 0) & (tau <= 112)
        hit = later & (kind == 0) & (gun == 1) & (i >= 0) & (v >= 0) & (i // 5 != v // 5) & (dmg > 0)
        hp[j] = tau[hit & (i == h[j])].min(initial=999)
        fire[j] = tau[later & shot & (i == h[j])].min(initial=999)
        incoming[j] = tau[hit & (v == h[j])].min(initial=999)
    t["signal"] = report
    later = y["later"]
    visual = geometry(d, later[:, None], r, t["seconds"][:, None] + 0.5)[:, 0, :, :, 3] > 0
    new = visual[z, h] & ~t["friend"]
    unique = new & ~visual[z, k]
    y.update(new=new, unique=unique, emitter=source, hp=hp, shot=fire, incoming=incoming)
    return d, t, y


def facing(t, h):
    z = np.arange(len(h))
    pose = t["now"][z, h]
    prev = t["past"][z, h]
    old = t["prior"][z, h]
    yaw = np.radians(pose[:, 3])

    def motion(current, past):
        delta = current[:, :3] - past[:, :3]
        change = np.radians(current[:, 3] - past[:, 3])
        return np.c_[
            norm(delta) / 64,
            delta[:, 2] / 64,
            (np.cos(yaw) * delta[:, 0] + np.sin(yaw) * delta[:, 1]) / 64,
            (np.cos(yaw) * delta[:, 1] - np.sin(yaw) * delta[:, 0]) / 64,
            np.sin(change),
            np.cos(change),
            abs(np.sin(change)),
            (current[:, 4] - past[:, 4]) / 60,
        ]

    seen = t["old_screen"][z, h] & ~t["friend"]
    bearing = sector(t["past"][:, :, :2] - prev[:, None, :2], pose[:, None, 3])
    state = np.c_[
        pose[:, 5] / 100,
        pose[:, 6] / 100,
        pose[:, 8].clip(0, 30) / 30,
        pose[:, 8] <= 0,
        pose[:, 9:12],
        pose[:, 14] > 0,
        prev[:, 14] > 0,
        t["activity"][z, h].reshape(len(z), -1),
        (np.eye(4)[bearing] * seen[:, :, None]).max(1),
    ]
    return np.c_[state, motion(pose, prev), motion(prev, old)]


def design(t):
    n = len(t["r"])
    z = np.arange(n)
    k, h = t["i"], t["peer"]
    kh = t["now"][z, k]
    hh = t["now"][z, h]
    diff = wrap(hh[:, 3] - kh[:, 3])
    t["diff"] = diff
    delta = kh[:, :3] - hh[:, :3]
    dist = norm(delta)
    t["dist"] = dist
    kb = np.radians(diff)
    vec = sector(delta, hh[:, 3])
    live = t["live"]
    shared = np.c_[
        np.ones(n),
        k < 5,
        t["seconds"] / 90,
        (live & t["friend"]).sum(1),
        (live & ~t["friend"]).sum(1),
        np.sin(kb),
        np.cos(kb),
        abs(diff) / 180,
        np.eye(4)[vec],
        dist.clip(0, 2000) / 1000,
        np.exp(-dist / 500),
        delta[:, 2].clip(-200, 200) / 200,
        t["geom"][z, h, k, :4],
        t["geom"][z, k, h, 3],
        facing(t, k),
        facing(t, h),
    ]
    pre, post, wrong = t["signal"][:, 0, :, :2], t["signal"][:, 0, :, 2:], t["signal"][:, 1, :, 2:]

    def count(v):
        return np.c_[v.sum(3).reshape(n, -1), v.any(2).sum(2)]

    def signal(v):
        return np.c_[v.reshape(n, -1), v.any(2).reshape(n, -1)]

    def bearings(v):
        return np.c_[signal(v), signal(v) * np.sin(kb[:, None]), signal(v) * np.cos(kb[:, None])]

    control = np.c_[shared, count(pre), count(post)]
    strong = np.c_[control, signal(pre)]
    mute = post & ~t["activity"][z, h, 1, None, 2:, None]

    def lateral(bits):
        side = bits[:, :, :, [1, 3]].any(2).astype(float)
        return np.c_[side.reshape(n, -1), (side[:, :, 0] - side[:, :, 1]) * np.sin(kb[:, None])]

    oldwrong = t["signal"][:, 1, :, :2]

    def hearing(a, b):
        return np.c_[control, lateral(a), lateral(b)]

    both = t["signal"][:, 0]
    hush = both & ~t["activity"][z, h, 1, None, :, None]
    muted = np.c_[shared, count(hush[:, :, :2]), count(hush[:, :, 2:])]
    return dict(
        compact=hearing(pre, post),
        before=np.c_[control, lateral(pre)],
        after=np.c_[control, lateral(post)],
        alternate=hearing(oldwrong, wrong),
        mutedir=np.c_[muted, lateral(hush[:, :, :2]), lateral(hush[:, :, 2:])],
        muted=muted,
        foot=hearing(pre[:, :1], post[:, :1]),
        shot=hearing(pre[:, 1:], post[:, 1:]),
        state=shared,
        count=control,
        prior=strong,
        own=np.c_[strong, bearings(post)],
        wrong=np.c_[strong, bearings(wrong)],
        pair=np.c_[strong, bearings(post), bearings(wrong)],
        early=np.c_[strong, bearings(post[:, :, :1])],
        late=np.c_[strong, bearings(post[:, :, 1:])],
        steps=np.c_[strong, bearings(post[:, :1])],
        guns=np.c_[strong, bearings(post[:, 1:])],
        mute=np.c_[strong, bearings(mute)],
    )


def outcomes(t, y):
    n = len(t["r"])
    z = np.arange(n)
    k, h = t["i"], t["peer"]
    now = t["now"]
    after = y["later"]
    valid = (after[z, h, 5] > 0) & (after[z, k, 5] > 0)
    shift = wrap(after[z, h, 3] - now[z, h, 3])
    target = wrap(after[z, h, 3] - after[z, k, 3])
    move = after[z, h, :2] - now[z, h, :2]
    yaw = np.deg2rad(now[z, h, 3])
    lateral = move[:, 1] * np.cos(yaw) - move[:, 0] * np.sin(yaw)
    y.update(shift=shift, target=target)
    turn = (abs(shift) >= 12) & (abs(shift) <= 150) & valid
    wider = (abs(target) >= 60) & (abs(target) >= abs(t["diff"]) + 20)

    def signed(v, m):
        return np.c_[(v > 0) & m, (v < 0) & m].astype(float)

    isolated = abs(wrap(t["diff"] + shift))
    helper_opens = (isolated >= 60) & (isolated >= abs(t["diff"]) + 20)
    return dict(
        widen=signed(shift, turn & wider),
        turn=signed(shift, turn),
        converge=signed(shift, turn & (abs(target) <= 60) & (abs(target) + 20 <= abs(t["diff"]))),
        hold=signed(shift, turn & (abs(wrap(after[z, k, 3] - now[z, k, 3])) < 12)),
        frozen=signed(shift, turn & helper_opens),
        robust=signed(shift, turn & helper_opens & wider),
        line=signed(shift, turn & y["unique"].any(1)),
        lateral=signed(lateral, valid & (abs(lateral) > 32)),
        clear=signed(shift, turn & wider & (y["shot"] > 32) & (y["incoming"] > 32)),
        # H dealt firearm HP after the turn clock, did not deal it earlier
        # and took no prior hit through the observation at +0.5 seconds.
        effective=signed(shift, turn & (y["hp"] > 32) & (y["hp"] <= 112) & (y["incoming"] > 32)),
    )


def forecast(d, t, x, labels):
    r = t["r"]
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(g, return_index=True, return_inverse=True)
    groups = r[ix]
    maps = d["map"].to_numpy()[groups]
    folds = dict(
        strict=list(partners(d, groups, 0, "both", True)),
        teams=list(partners(d, groups, 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for sets in folds.values():
        assert (sum(q.astype(int) for _, q in sets) == 1).all()
    out = {split: {} for split in folds}
    for model, features in x.items():
        p = ridge(features, np.column_stack(list(labels.values())), r >= 0, b, folds, 65, True)
        for split in folds:
            raw = p[split].reshape(len(r), -1, 2).clip(0, 1)
            out[split][model] = raw / raw.sum(2, keepdims=True).clip(min=1)
    return out


def brier(p, q):
    v = p - q
    return np.square(v).sum(1) + np.square(v.sum(1))


def compare(d, t, labels, pred, rows):
    for split, model in pred.items():
        for scope, mask in dict(
            all=t["r"] >= 0,
            near=t["dist"] <= 600,
            aligned=abs(t["diff"]) < 60,
            quiet=~t["activity"][np.arange(len(t["r"])), t["peer"], 1, 2:].any(1),
        ).items():
            if scope != "all" and split != "strict":
                continue
            ci = bootstrap(d, t["r"][mask])
            for j, (endpoint, label) in enumerate(labels.items()):
                if endpoint not in ("widen", "turn", "converge", "hold", "frozen", "robust") and (
                    scope != "all" or split != "strict"
                ):
                    continue
                err = {k: brier(p[mask, j], label[mask]) for k, p in model.items()}
                refs = ["prior", "wrong"]
                if scope == "all" and split == "strict" and j <= 1:
                    refs.extend(["count", "state", "steps", "guns", "early", "late", "mute", "pair"])
                for ref in refs:
                    rows.append(
                        dict(
                            scope=scope,
                            split=split,
                            endpoint=endpoint,
                            model="own",
                            ref=ref,
                            n=mask.sum(),
                            events=label[mask].sum(),
                            base=err[ref].mean(),
                            brier=err["own"].mean(),
                            **ci(err[ref] - err["own"]),
                        )
                    )

                if scope == "all":
                    refs = ["count", "alternate"]
                    if split == "strict" and j <= 1:
                        refs.extend(["before", "after", "foot", "shot", "muted"])
                    for ref in refs:
                        modelname = "mutedir" if ref == "muted" else "compact"
                        rows.append(
                            dict(
                                scope=scope,
                                split=split,
                                endpoint=endpoint,
                                model=modelname,
                                ref=ref,
                                n=mask.sum(),
                                events=label[mask].sum(),
                                base=err[ref].mean(),
                                brier=err[modelname].mean(),
                                **ci(err[ref] - err[modelname]),
                            )
                        )


def audit(d, t, y, labels, rows):
    n = len(t["r"])
    ix = np.arange(n)
    h = t["peer"]
    alive = y["later"][ix, h, 5] > 0
    both = alive & (y["later"][ix, t["i"], 5] > 0)
    quiet = (~t["activity"][ix, h, 1].any(1)) & ~(t["old_screen"][ix, h] & ~t["friend"]).any(1)
    prior = wrap(t["now"][ix, h, 3] - t["past"][ix, h, 3])
    old = wrap(t["past"][ix, h, 3] - t["prior"][ix, h, 3])
    step = t["signal"][:, 0, 0]
    gun = t["signal"][:, 0, 1]

    def pulse(q):
        seen = q.any(1)
        return seen[:, 1].astype(int) - seen[:, 3]

    def turn(v):
        return np.sign(v) * ((abs(v) >= 12) & (abs(v) <= 150))

    def signed(q):
        return q[:, 0] - q[:, 1]

    donor = pulse(t["signal"][:, 1].any(1))
    for channel, signal in dict(step=step, gun=gun, combined=step | gun).items():
        side = pulse(signal)
        before = pulse(signal[:, :2])
        now = pulse(signal[:, 2:])
        stable = (abs(prior) < 12) & (abs(old) < 12)
        for scope, mask in dict(
            all=side != 0,
            fresh=(side != 0) & (now == side) & ~signal[:, :2, [1, 3]].any((1, 2)) & stable,
            pre=(side != 0) & (before == side) & ~signal[:, 2:, [1, 3]].any((1, 2)),
            private=(side != 0) & (donor == 0),
            stable=(side != 0) & stable,
            quiet=(side != 0) & stable & quiet,
            separated=(side * t["diff"] >= 10) & (abs(t["diff"]) <= 90),
            together=(side * t["diff"] <= -10) & (abs(t["diff"]) <= 90),
        ).items():
            if mask.sum() < 20:
                continue
            ci = bootstrap(d, t["r"][mask])
            tests = dict(turn=signed(labels["turn"]), widen=signed(labels["widen"]))
            if scope in ("separated", "together", "all", "fresh"):
                tests.update(frozen=signed(labels["frozen"]), robust=signed(labels["robust"]))
            if scope == "all":
                tests.update(
                    converge=signed(labels["converge"]),
                    hold=signed(labels["hold"]),
                    line=signed(labels["line"]),
                    prior=turn(prior),
                    lead=turn(old),
                    clear=signed(labels["clear"]),
                    effective=signed(labels["effective"]),
                    adjust=signed(labels["turn"]) - turn(old),
                )
            for target, val in tests.items():
                v = (side * val)[mask]
                rows.append(
                    dict(
                        split="raw",
                        scope=scope,
                        endpoint=target,
                        model=channel,
                        ref="opposite",
                        n=mask.sum(),
                        events=(v > 0).sum(),
                        opposite=(v < 0).sum(),
                        **ci(v),
                    )
                )
            if channel == "combined" and scope == "all":
                for target, q in dict(turned=turn(y["shift"]) * side > 0, other=turn(y["shift"]) * side <= 0).items():
                    m = mask & both & q
                    s = np.where(side > 0, 1, 3)
                    agent = y["emitter"][ix, :, s]
                    later = (agent & y["unique"]).any(1)
                    for label, v in dict(
                        screen=y["unique"].any(1),
                        same_source=later,
                        hp=y["hp"] <= 112,
                        hurt=y["incoming"] <= 112,
                        win=y["win"],
                    ).items():
                        rows.append(
                            dict(
                                split="descriptive",
                                scope=target,
                                model=channel,
                                endpoint=label,
                                n=m.sum(),
                                events=v[m].sum(),
                                **bootstrap(d, t["r"][m])(v[m]),
                            )
                        )


def alerts(d, t, y, labels, pred, rows):
    # Each threshold separately, never select by future outcomes.
    r = t["r"]
    n = len(r)
    ix = np.arange(n)
    h = t["peer"]
    sig = t["signal"][:, 0]
    seen = sig.any((1, 2))
    fresh = seen[:, 1] ^ seen[:, 3]
    strict = pred["strict"]
    quiet = (~t["activity"][ix, h, 1].any(1)) & ~(t["old_screen"][ix, h] & ~t["friend"]).any(1)
    for j, (name, label) in enumerate(labels.items()):
        if name not in ("widen", "turn", "converge"):
            continue
        for model in ("compact", "count", "alternate"):
            p = strict[model][:, j]
            sign = np.argmax(p, axis=1)
            top = p.max(1)
            match = label[ix, sign] > 0
            for scope, use in dict(global_call=ix >= 0, quiet_call=fresh & quiet).items():
                if scope != "global_call" and model != "compact":
                    continue
                for threshold in [0.3, 0.4, 0.5] if name == "turn" else [0.08, 0.12, 0.2]:
                    ids = first(r, t["clock"], top, use & (top >= threshold))
                    if len(ids) < 10:
                        continue
                    good = match[ids]
                    hit = ids[good]
                    rows.append(
                        dict(
                            scope=scope,
                            split="strict",
                            model=model,
                            endpoint=name,
                            n=len(ids),
                            events=good.sum(),
                            rate=good.mean(),
                            pred=top[ids].mean(),
                            threshold=threshold,
                            possible=len(np.unique(r[use])),
                            unhurt=((y["incoming"][hit] > 32) & (y["shot"][hit] > 32)).sum(),
                            wider=labels["widen"][hit, sign[hit]].sum(),
                            screen=y["unique"][hit].any(1).sum(),
                            before_hit=((y["hp"][hit] >= 64) & (y["hp"][hit] <= 112)).sum(),
                            **bootstrap(d, r[ids])(good - top[ids]),
                        )
                    )
                    if model == "compact" and threshold == 0.3 and scope == "quiet_call":
                        for sample in (
                            good
                            & (labels["robust"][ids, sign[ids]] > 0)
                            & (y["shot"][ids] > 32)
                            & (y["incoming"][ids] > 32),
                            good & (labels["widen"][ids, sign[ids]] > 0),
                            good & y["unique"][ids].any(1),
                            (~good) & (y["later"][ids, h[ids], 5] > 0) & (y["later"][ids, t["i"][ids], 5] > 0),
                        ):
                            cand = ids[sample]
                            if not len(cand):
                                continue
                            k = cand[top[cand].argmax()]
                            g = d.iloc[r[k]]
                            print(
                                g.pair,
                                g["map"],
                                g["round"],
                                t["clock"][k],
                                t["i"][k] + 1,
                                h[k] + 1,
                                "dist",
                                t["dist"][k],
                                "side",
                                sign[k],
                                "p",
                                top[k],
                                "actual",
                                y["shift"][k],
                                "separation",
                                t["diff"][k],
                                y["target"][k],
                                "H dealt/hurt/fired",
                                y["hp"][k],
                                y["incoming"][k],
                                y["shot"][k],
                                "H signal",
                                sig[k].nonzero(),
                                "K signal",
                                t["signal"][k, 1].nonzero(),
                                "unique",
                                y["unique"][k].nonzero(),
                                "emitter",
                                y["emitter"][k].nonzero(),
                                "win",
                                y["win"][k],
                                flush=True,
                            )


def main():
    d, t, y = data()
    x = design(t)
    labels = outcomes(t, y)
    pred = forecast(d, t, x, labels)
    rows = []
    compare(d, t, labels, pred, rows)
    audit(d, t, y, labels, rows)
    alerts(d, t, y, labels, pred, rows)
    outward(d, t, labels, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "bastnasiteview.csv", index=False, float_format="%.8f")


def outward(d, t, labels, pred, rows):
    """Control the mechanically easier outward turn by evaluating the same
    side irrespective of cue. Compare residuals vs held unsigned model.
    Activity locations are still confounded by threat, map, intent.
    """
    sig = t["signal"][:, 0].any((1, 2))
    side = sig[:, 1].astype(int) - sig[:, 3]
    initial = t["diff"]
    use = (side != 0) & (abs(initial) >= 10) & (abs(initial) <= 90)
    side_out = (initial < 0).astype(int)
    idx = np.flatnonzero(use)
    r = t["r"][idx]
    outward_signal = (side * initial > 0)[idx]
    grp = pd.factorize(d.series.iloc[r])[0]
    n = grp.max() + 1
    b = np.random.default_rng(9).multinomial(n, np.ones(n) / n, size=5000)
    for j, (target, q) in enumerate(labels.items()):
        if target not in ("turn", "frozen", "widen", "robust", "effective"):
            continue
        truth = q[idx, side_out[idx]]
        baseline = pred["strict"]["count"][idx, j, side_out[idx]]
        residual = truth - baseline
        for signal in [True, False]:
            mask = outward_signal == signal
            rows.append(
                dict(
                    scope="outward" if signal else "inward",
                    split="strict",
                    endpoint=target,
                    model="outward_rate",
                    ref="count",
                    n=mask.sum(),
                    events=truth[mask].sum(),
                    pred=baseline[mask].mean(),
                    rate=truth[mask].mean(),
                    **bootstrap(d, r[mask])(residual[mask]),
                )
            )

        def means(mask, residual=residual):
            return (b @ np.bincount(grp[mask], residual[mask], minlength=n)) / (b @ np.bincount(grp[mask], minlength=n))

        lo, hi = np.quantile(means(outward_signal) - means(~outward_signal), [0.025, 0.975])
        rows.append(
            dict(
                scope="out_minus_in",
                split="strict",
                endpoint=target,
                model="outward_rate",
                ref="count",
                n=len(idx),
                events=truth.sum(),
                series=n,
                gain=residual[outward_signal].mean() - residual[~outward_signal].mean(),
                low=lo,
                high=hi,
            )
        )
        for k in ["count", "alternate"]:
            err = (truth - pred["strict"]["compact"][idx, j, side_out[idx]]) ** 2
            other = (truth - pred["strict"][k][idx, j, side_out[idx]]) ** 2
            rows.append(
                dict(
                    scope="lateral_signal",
                    split="strict",
                    endpoint=target,
                    model="outward_brier",
                    ref=k,
                    n=len(idx),
                    events=truth.sum(),
                    base=other.mean(),
                    brier=err.mean(),
                    **bootstrap(d, r)(other - err),
                )
            )


if __name__ == "__main__":
    main()
