"""Competing engagements before a plant, all development windows.

Target: at least one firearm injury between a living T and CT in the
next 1..192 ticks, through round end. Neither currently has a static ray
to any of four samples on the other. Rivalry and cover use all other live
players, including visible ones. No future input except training labels.

A competing rival can divide attention or attract support. Compare the
focal pair alone, competitors near and aligned to the focal players, and
specific allies facing their teammate's opponent. For the placebo, assign
a different living nonfocal teammate's angles, shot and readiness to the
same helper position. Match by closest last-half-second displacement.
This preserves the true pair, rival geometry and motion. Angles do not
measure gaze. Reported step radii and sampled sight are opportunity
estimates. No listener receipts, masking, intent or causality inferred.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from gapvoice16 import steps
from history16 import OUT, development, load_forecasts
from presscover16 import intervals
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def inputs(d, h):
    x = h[:, -1]
    pre = ~x[:, :, 13].any(1)
    live = x[:, :, 5] > 0
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1].any(-1)
    r, i, j = np.where(
        pre[:, None, None] & live[:, :5, None] & live[:, None, 5:] & ~(wall | wall.swapaxes(1, 2))[:, :5, 5:]
    )
    j += 5
    view = np.load(OUT / "pastview-local.npz")
    possible = view["possible"]
    flash = view["flash"][:, -1] > 0
    smoke = view["smoke"][:, -1]
    # Static wall projection in 0.5 seconds. No extrapolation of smoke.
    opening = np.load(OUT / "projectray-local.npy", mmap_mode="r")[:, :, :, 0, 1]
    opening = opening | opening.swapaxes(1, 2)
    sound = np.load(OUT / "demosound-local.npz")
    events = sound["events"][:, -4:, :, 1]
    reach = steps(h, np.arange(len(d)), events)
    nearstep = (reach > 0).any(1)
    audible = nearstep[r, i, j] | nearstep[r, j, i]
    emitted = (events[..., 0] > 0).any(1)
    seen = possible[:, -5:-1].any(1)
    prior = seen[r, i, j] | seen[r, j, i]
    fired = np.load(OUT / "fireclock-local.npz")["counts"]
    shots = fired.any(1)
    clip = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    ready = (clip[..., 0] >= 4) & (clip[..., 1] > 0) & (clip[..., 2] == 0) & ~flash
    pos = x[..., :3]
    vel = pos - h[:, -2, :, :3]
    speed = np.linalg.norm(vel, axis=2).clip(max=135) / 125
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    near = np.exp(-dist / 850)
    facing = np.exp(-degrees(x) / 18)
    recent = np.exp(-degrees(h[:, -2]) / 18)
    gap = dist[r, i, j]
    p = near[r, i, j]
    a, b = facing[r, i, j], facing[r, j, i]
    align = a * b
    cross = opening[r, i, j]
    approach = (np.linalg.norm(h[r, -2, i, :3] - h[r, -2, j, :3], axis=1) - gap).clip(-250, 250) / 200
    size = live.reshape(-1, 2, 5).sum(2)[r] / 5
    f = np.c_[
        size, d.seconds.to_numpy()[r] / 115, p, p * p, np.maximum(a, b), np.minimum(a, b), align, p * (a + b), p * align
    ]
    move = np.c_[
        speed[r, i] + speed[r, j],
        speed[r, i] * speed[r, j],
        approach,
        p * approach,
        recent[r, i, j] + recent[r, j, i],
        ready[r, i].astype(int) + ready[r, j],
        flash[r, i] | flash[r, j],
        cross,
        cross * align,
        cross * p,
        smoke[r, i, j] | smoke[r, j, i],
    ]
    assert (events[..., 2][events[..., 0] > 0] == 1100).all()
    pulses = shots[r, i] | shots[r, j]

    # Attribute steps in ages 32..127 to a source only once per time bin.
    # Change in alignment follows that bin's right boundary through cutoff.
    def orient(src, listener):
        v = []
        prev = []
        for k in range(3):
            point = events[r, k, src, 3:5]

            def match(t, point=point):
                delta = point - h[r, t, listener, :2]
                az = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
                return np.exp(-abs((az - h[r, t, listener, 3] + 180) % 360 - 180) / 20)

            v.append((reach[r, k, src, listener] > 0) * (match(-1) - match(k - 4)))
            # Compare an equal-length pre-window strictly before this bin.
            prev.append((reach[r, k, src, listener] > 0) * (match(k - 5) - match(2 * k - 8)))
        return np.mean(v, axis=0), np.mean(prev, axis=0)

    # k=0 bin ends at -96 ticks. The pre-window ends at -128 ticks.
    after, trend = orient(i, j)
    after2, trend2 = orient(j, i)
    react = after + after2
    history = np.c_[
        prior,
        pulses,
        shots[r, i] & shots[r, j],
        fired[r, -1, i].astype(bool) | fired[r, -1, j].astype(bool),
        emitted[r, i] | emitted[r, j],
        prior * cross,
    ]
    cues = np.c_[audible, nearstep[r, i, j] & nearstep[r, j, i], react, audible * align]
    # For each A vs B, list C, a living ally of B. C can take A's
    # attention (A -> C) or already be pressuring A (C -> A).
    yaw = np.deg2rad(x[..., 3])
    direction = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)

    def rivals(u, v):
        others = v[:, None] // 5 * 5 + (v[:, None] + np.arange(1, 5)) % 5
        z = r[:, None]
        ok = live[z, others]
        actor = u[:, None]
        proximity = near[z, actor, others] * ok
        prospective = opening[z, actor, others] & ok
        engaged = possible[z, -1, actor, others] & ok
        watching = facing[z, actor, others] * proximity
        angle = pos[z, actor, :2] - pos[z, others, :2]
        angle /= np.linalg.norm(angle, axis=2, keepdims=True).clip(min=1)
        target = watching.max(1)
        # Preserve all C positions and the focal A,B features. Select
        # closest speed among distinct live C alternatives, else identity.
        diff = abs(speed[z, others, None] - speed[z, others][:, None, :])
        accept = ok[:, None, :] & ~np.eye(4, dtype=bool)
        best = np.where(accept, diff, 10).argmin(2)
        swap = np.where(accept.any(2), np.take_along_axis(others, best, axis=1), others)
        assert (live[z, swap] | ~ok).all() and (swap != v[:, None]).all()
        changed = ok & (swap != others)

        def cover(slot):
            cosine = (direction[z, slot] * angle).sum(2)
            aim = np.exp(-np.arccos(np.clip(cosine, -1, 1)) / 0.32)
            guard = aim * proximity * ready[z, slot]
            return np.column_stack(
                [
                    guard.max(1),
                    (guard * prospective).max(1),
                    (guard * shots[z, slot]).max(1),
                    (guard * facing[z, actor, others]).max(1),
                ]
            )

        geometry = np.c_[
            proximity.max(1),
            target,
            engaged.any(1),
            prospective.any(1),
            (possible[z, -1, others, actor] & ok).any(1),
            (target > facing[r, u, v] * p),
        ]
        return geometry, cover(others), cover(swap), changed.any(1)

    g, l, w, swap = rivals(i, j)
    h2, l2, w2, swap2 = rivals(j, i)
    comp = np.maximum(g, h2)
    rivalry = np.c_[comp, comp[:, 1] * p, comp[:, 1] * align, comp[:, 2] * cross]

    def linked(m, n):
        top = np.maximum(m, n)
        return np.c_[top, top[:, 0] * align, top[:, 0] * cross]

    raw = (events[..., 0] > 0) & ((events[..., 1] + np.arange(3, -1, -1)[None, :, None] * 32) > 0)
    emitted_t, emitted_ct = raw.any(1)[r, i], raw.any(1)[r, j]
    current = (gap <= 1100) & (emitted_t | emitted_ct)
    now = np.c_[current, (gap <= 1100) & emitted_t & emitted_ct, current * align]
    blocks = dict(
        now=now,
        face=f,
        move=move,
        history=history,
        radius=cues[:, [0, 1, 3]],
        trend=(trend + trend2)[:, None],
        cues=cues,
        rivals=rivalry,
        link=linked(l, l2),
        wrong=linked(w, w2),
    )
    flags = dict(
        step=audible,
        fire=pulses,
        sight=prior,
        projected=cross,
        swapped=swap | swap2,
        occupied=comp[:, 2] > 0,
        primary=comp[:, 5] == 0,
        no_cues=~(prior | pulses | audible),
    )
    return r, blocks, flags, i, j


def labels(r, i, j):
    z = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    times = np.stack([np.where(a > 0, a, 999) for a in (z[r, i, j], z[r, j, i])])
    return times.min(0), times.max(0) <= 192


def train(d, r, b, y):
    """Held by both team identities, event and map simultaneously.

    Retain all training windows with a projected ray or separation
    <=1178.35 units and a fixed independent 1/15 draw of the rest. This
    depends on the covariates only. No label-based sampling. Held pairs
    are scored exhaustively.
    """
    n = len(load_forecasts()[0])
    choose = np.random.default_rng(16).integers(0, 15, len(r)) == 0
    q = np.flatnonzero(choose | (b["face"][:, 3] >= 0.25) | (b["move"][:, 7] > 0))
    names = dict(
        face=["face"],
        move=["face", "move"],
        history=["face", "move", "history"],
        cues=["face", "move", "history", "cues"],
        rivals=["face", "move", "history", "cues", "rivals"],
    )
    names.update(
        now=names["history"] + ["now"],
        radius=names["history"] + ["radius"],
        pretrend=names["history"] + ["radius", "trend"],
    )
    names.update(link=names["rivals"] + ["link"], wrong=names["rivals"] + ["wrong"])
    out = {key: np.full(len(r), np.nan) for key in names}
    seen = np.zeros(len(r), int)
    index = np.unique(r)
    seen_ids = np.searchsorted(index, r)
    pool = {key: value[q].astype(float) for key, value in b.items()}
    for a, test in partners(d, index, n, "both", True):
        tr = a[seen_ids[q]]
        te = np.flatnonzero(test[seen_ids])
        seen[te] += 1
        assert not set(d["map"].iloc[index[a]]) & set(d["map"].iloc[index[test]])
        for key, keys in names.items():
            x = np.concatenate([pool[k][tr] for k in keys], axis=1)
            model = LogisticRegression(C=0.8, solver="newton-cholesky", tol=1.0e-6, max_iter=50)
            model.fit(x, y[q[tr]])
            assert model.n_iter_.max() < 50
            z = np.concatenate([b[k][te] for k in keys], axis=1)
            out[key][te] = expit(model.decision_function(z))
    assert (seen == 1).all() and all(np.isfinite(p).all() for p in out.values())
    return out


def evaluate(d, r, flags, lag, pred, both):
    # Event bootstrap. Retain overlapping landmarks, including those
    # close to round end. Also report equal-round and equal-event gains.
    n = len(load_forecasts()[0])
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    observed = lag <= 192
    refs = dict(
        face="face",
        move="face",
        history="move",
        now="history",
        radius="history",
        pretrend="radius",
        cues="history",
        rivals="cues",
        link="rivals",
        wrong="rivals",
    )
    scopes = dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        **flags,
        secondary=~flags["primary"],
        step_hidden=flags["step"] & ~(flags["fire"] | flags["sight"]),
        projected_primary=flags["projected"] & flags["primary"],
        projected_secondary=flags["projected"] & ~flags["primary"],
    )
    for scope, mask in scopes.items():
        diff = intervals(d.iloc[r[mask]])
        y = observed[mask]
        losses = {key: (p[mask] - y) ** 2 for key, p in pred.items()}
        for key, l in losses.items():
            alt = diff(l - losses["link"])
            compare = diff(l - losses["cues"])
            exact = diff(l - losses["radius"])
            yield dict(
                kind="brier",
                scope=scope,
                model=key,
                ref=refs[key],
                n=len(y),
                rounds=np.unique(rd[mask]).size,
                hits=y.sum(),
                mutual=both[mask].sum(),
                rate=y.mean(),
                mean=pred[key][mask].mean(),
                brier=l.mean(),
                **diff(losses[refs[key]] - l),
                radius_gain=exact["gain"],
                radius_low=exact["low"],
                radius_high=exact["high"],
                cue_gain=compare["gain"],
                cue_low=compare["low"],
                cue_high=compare["high"],
                link_gain=alt["gain"],
                link_low=alt["low"],
                link_high=alt["high"],
            )


def calls(d, r, flags, lag, pred, both):
    """First crossing per round, max score at that instant. Compare pair
    identities at identical moments and disclose all failed warnings.
    A second call type uses the first projected opening, without a score
    gate. Confidence intervals are for the precision difference (not Brier).
    """
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    count = np.bincount(r, minlength=len(d))
    starts = np.cumsum(count) - count
    assert np.all(np.diff(r) >= 0)

    def choose(p):
        best = np.maximum.reduceat(p, starts[count > 0])
        hits = np.flatnonzero(p == np.repeat(best, count[count > 0]))
        out = np.full(len(d), -1)
        out[r[hits[::-1]]] = hits[::-1]
        return out

    def first(a):
        k = a[np.lexsort((clock[a], rd[a]))]
        return k[np.unique(rd[k], return_index=True)[1]]

    ranks = {k: choose(v) for k, v in pred.items()}
    for label, sel in [("projected", choose(np.where(flags["projected"], pred["face"], -1)))] + list(ranks.items()):
        idx = sel[sel >= 0]
        for threshold in (0.0,) if label == "projected" else (0.30, 0.50, 0.70):
            pick = first(idx[flags["projected"][idx] if label == "projected" else pred[label][idx] >= threshold])
            if len(pick) < 20:
                continue
            gain = intervals(d.iloc[r[pick]])
            y = lag[pick] <= 192
            for comparator in ("face", "move", "link", "wrong"):
                other = ranks[comparator][r[pick]]
                assert np.array_equal(r[pick], r[other])
                good = lag[other] <= 192
                yield dict(
                    kind="call",
                    scope=threshold,
                    model=label,
                    ref=comparator,
                    n=len(pick),
                    rounds=np.unique(rd).size,
                    hits=y.sum(),
                    mutual=both[pick].sum(),
                    rate=y.mean(),
                    mean=pred[label][pick].mean() if label in pred else np.nan,
                    half=(y & (lag[pick] >= 32)).sum(),
                    one=(y & (lag[pick] >= 64)).sum(),
                    lead=np.median(lag[pick][y]) / 64 if y.any() else np.nan,
                    different=(pick != other).sum(),
                    alternate=good.sum(),
                    projected=flags["projected"][pick].sum(),
                    primary=flags["primary"][pick].sum(),
                    active=flags["occupied"][pick].sum(),
                    **gain(y.astype(int) - good),
                )


def main():
    d, h, _, _ = development()
    r, b, m, i, j = inputs(d, h)
    lag, both = labels(r, i, j)
    p = train(d, r, b, lag <= 192)
    out = pd.DataFrame([*evaluate(d, r, m, lag, p, both), *calls(d, r, m, lag, p, both)])
    out.round(9).to_csv(OUT / "commitpair.csv", index=False)
    print(
        out.loc[(out.scope == "all") | ((out.kind == "call") & (out.ref == "face") & (out.scope == 0.5))][
            ["kind", "scope", "model", "n", "hits", "rate", "mean", "brier", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
