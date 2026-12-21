"""Can a replay forecast distinguish a pause from a sustained push?

Measure movement of all current survivors over the last eight seconds.
Score synchronized runs, reversals, local support and approach, and where
an actor moves after a possible visual or sound cue. Half-second steps
and sampled lines are exposure proxies, not evidence of attention.
The same historical log-odds shifts are tested against Larch's separate
fixed-clock and round-balanced estimates. All samples are development only.
'combo' adds half the tempo and half the cue corrections to resolution
odds, plant odds conditional on resolution, and T odds on a no-plant end.
'resolve_' uses unchanged Larch conditional win rates inside the four
branches. Other win rows include direct updates for the winner alone.
The combinations follow exploratory comparisons in the development data.
Fit all four splits with no arguments, or --split for each, then --score.
"""

import argparse

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from keelearly16 import solve
from larchearly16 import COL, LINK, WIN
from order16 import weights
from passagegrid16 import read
from scipy.special import expit
from tidetail16 import intervals


def path(split):
    return OUT / f"marshearly-{split}-local.npz"


def norm(v):
    return np.sqrt((v * v).sum(-1))


def packet(r, x, live, carrier, dist):
    # Actual half-second endpoint clock. Pair distances are always
    # evaluated among opponents with both players alive at the pause.
    n = len(r)
    xy = x[..., :2]
    delta = np.diff(xy, axis=1)
    step = norm(delta) * 2 * live[:, None, :]
    foot = step > 145
    still = step < 35
    pace = step.clip(0, 260) / 240
    speed = pace[:, -2:].mean(1)
    long = pace[:, :-2].mean(1)
    change = speed - long
    peak = norm(xy[:, -1] - xy[:, 0]).clip(0, 2000) / 2000
    previous = xy[:, -5] - xy[:, 0]
    motion = xy[:, -1] - xy[:, -5]
    angular = (motion * previous).sum(2) / (norm(previous) * norm(motion)).clip(min=30_000)
    c = carrier
    team = np.repeat(np.arange(2), 5)
    opp = (team[:, None] != team) & live[:, None] & live[:, :, None]
    ally = (team[:, None] == team) & live[:, None] & live[:, :, None] & ~np.eye(10, dtype=bool)

    def spatial(t):
        point = x[:, t, :, :3]
        p = norm(point[:, :, None] - point[:, None])
        enemy = np.where(opp, p, 1e6).min(2)
        friend = np.where(ally, p, 1e6).min(2)
        return np.exp(-enemy / 750), np.exp(-friend / 550)

    risk, support = spatial(-1)
    former, backup = spatial(0)
    recent, buddy = spatial(-5)
    # C4 focus inferred by current carrier, or nearby attackers if loose.
    presence = np.exp(-dist / 850) * live[:, None]
    focus = np.where(c.any(1), (c[:, None] * dist).sum(2).argmin(1), presence[:, :, :5].sum(2).argmax(1))
    i = np.arange(n)
    close = presence[i, focus]
    other = presence[i, 1 - focus]
    push = close - other

    def sums(z):
        return (z * live).reshape(n, 2, 5).sum(2)

    def carrier_value(z):
        return (z * c).sum(1)

    def since(z):
        u = z * live[:, None]
        qty = u.reshape(n, 16, 2, 5).sum(3)
        return np.c_[qty.mean(1), qty[:, -4:].mean(1), qty.std(1), qty.max(1)]

    def pack(*args):
        return np.column_stack([sums(v) for v in args])

    def sync(z):
        p = z.reshape(n, 16, 2, 5).sum(3)
        # Number of teammate pairs in the same state in a bin.
        return (p * (p - 1) / 2).mean(1)

    run = foot.mean(1)
    static = still.mean(1)
    time = np.c_[
        since(foot),
        since(still),
        sync(foot),
        sync(still * live[:, None]),
        pack(peak, angular, change.clip(0), (-change).clip(0), run * speed, static * speed),
        carrier_value(run),
        carrier_value(static),
        carrier_value(peak),
    ]
    instant = np.c_[
        pack(
            speed,
            step[:, -1] > 145,
            step[:, -1] < 35,
            risk,
            support,
            close,
            risk * close,
            speed * close,
            speed * support,
            risk * speed,
        ),
        carrier_value(speed),
    ]
    with np.load(OUT / "pastview-local.npz") as f:
        possible = f["possible"][r]
        flash = f["flash"][r]
    with np.load(OUT / "demosound-local.npz") as f:
        e = f["events"][r, :, :, 1]
    # Most recent emitted step per bin, using the listener position
    # at that bin endpoint. Lag 0..31 maps to the final endpoint.
    source = e[:, :, None, :, 3:6]
    listener = x[:, -8:, :, :3]
    witness = (e[:, :, None, :, 0] > 0) & (norm(listener[:, :, :, None] - source) <= e[:, :, None, :, 2])
    threat = (team[:, None] != team)[None, None]
    heard = (witness & threat).any(3)
    view = (possible[:, 1:] & threat).any(3)
    audible = e[:, :, :, 0] > 0
    hit = x[:, -9:-1, :, 5] > x[:, -8:, :, 5]
    cue = heard | view | hit
    surprise = cue[:, :6].any(1)
    alarm = cue[:, 6:].any(1)
    # Movement in the second after a cue, relative to the second
    # before the bin starts. The final two bins have no full response.
    before = (pace[:, 6:12] + pace[:, 7:13]) * 0.5
    after = (pace[:, 9:15] + pace[:, 10:16]) * 0.5
    react = after - before
    with np.load(OUT / "fireclock-local.npz") as f:
        shot = f["counts"][r].sum(1) > 0
    contacts = pack(heard.any(1), view.any(1), hit.any(1), audible.mean(1), shot, (flash > 0).any(1), alarm, surprise)
    recent_damage = (x[:, 0, :, 5] - x[:, -1, :, 5]) / 100
    dropped = (x[:, 0, :, 5] > 0) & ~live
    contacts = np.c_[contacts, sums(recent_damage), dropped.reshape(n, 2, 5).sum(2)]
    peer = rotate(live)

    def response(mistake=False, back=False):
        v = np.arange(n)[:, None, None]
        a = np.arange(6)[None, :, None]
        pu = peer[:, None, :] if mistake else np.arange(10)[None, None]
        pick = react[v, a, pu]
        if back:
            pick = -pick
        out = []
        for event in (heard, view, hit, audible):
            valid = event[:, :6]
            out.extend([sums((valid * pick.clip(min=0)).mean(1)), sums((valid * (-pick).clip(min=0)).mean(1))])
        movement = peer if mistake else np.broadcast_to(np.arange(10), peer.shape)
        h = np.take_along_axis(speed, movement, axis=1)
        z = np.take_along_axis(change, movement, axis=1) * (-1 if back else 1)
        return np.c_[*out, pack(alarm * h, surprise * z, surprise * support, surprise * close)]

    def progress(wrong=False, reverse=False):
        u = peer if wrong else np.broadcast_to(np.arange(10), peer.shape)

        def own(v):
            return np.take_along_axis(v, u, axis=1)

        a = own(risk - former)
        b = own(support - backup)
        z = own(risk - recent)
        z2 = own(support - buddy)
        if reverse:
            a, b, z, z2 = -a, -b, -z, -z2
        return np.c_[
            pack(
                a,
                b,
                z,
                z2,
                a * close,
                b * close,
                z * close,
                z2 * close,
                own(run) * close,
                own(static) * close,
                own(run) * risk,
                own(peak) * support,
                own(change) * risk,
                own(change) * push,
                a * support,
                b * risk,
            ),
            carrier_value(a),
            carrier_value(b),
            carrier_value(own(change)),
        ]

    return dict(
        current=instant,
        tempo=time,
        cues=contacts,
        response=response(),
        peer=response(True),
        back=response(False, True),
        space=progress(),
        swap=progress(True),
        away=progress(False, True),
    )


def inputs():
    d, h = development()[:2]
    t = read()
    r = t["r"]
    frame = d.iloc[r].reset_index(drop=True)
    x = h[r].astype("f")
    with np.load(OUT / "pressgrid-local.npz") as f:
        dist = f["dist"][r, :, -1, :, 0]
        live = f["live"][r]
        carrier = f["carrier"][r]
    np.testing.assert_array_equal(live, x[:, -1, :, 5] > 0)
    assert not ((x[:, 1:, :, 5] > 0) & (x[:, :-1, :, 5] <= 0)).any()
    with np.load(OUT / "breachfield-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        state = np.c_[f["state"], f["route"], t["end"]]
    # Ground clocks remain in scope. Tactical role and pressure
    # features only refer to poses through the cutoff.
    markers = packet(r, x, live, carrier, dist)
    target = t["y15"] - (t["y15"] >= 2)
    y = frame.win.to_numpy(int)
    joint = np.where(target < 2, 2 * target + y, 2 + target)
    np.testing.assert_array_equal(joint % 2, y)
    return dict(frame=frame, y=y, target=target, joint=joint, r=r, base=state, left=t["left"], markers=markers)


def feature_matrix(z):
    features = z["markers"]
    # Only position, state and the last motion have no deeper trajectory.
    blocks = {"base": np.c_[z["base"], features["current"]]}
    order = ["tempo", "space", "cues", "response"]
    blocks.update({k: features[k] for k in order})
    fixed = np.concatenate(list(blocks.values()), axis=1).astype("f")
    groups = {}
    j = 0
    for k, v in blocks.items():
        groups[k] = np.arange(j, j + v.shape[1])
        j += v.shape[1]
    shared = groups["base"]
    scope = {}
    for label, keys in [
        ("pace", ["tempo"]),
        ("space", ["space"]),
        ("motion", order[:2]),
        ("cue", ["cues"]),
        ("prior", order[:3]),
        ("full", order),
    ]:
        scope[label] = np.r_[shared, np.concatenate([groups[k] for k in keys])]
    # Tempo columns are summaries of running and stillness (0:16),
    # synchronized movement (16:20), movement spans / alignment
    # (20:32), and C4 carrier state (32:35). See packet for cue order.
    c = groups["cues"]
    t = groups["tempo"]
    for key, cols in dict(
        sound=c[[0, 1, 6, 7, 8, 9]],
        view=c[[2, 3, 4, 5, 10, 11]],
        loss=c[16:20],
        prior_cues=c[:16],
        team=t[:16],
        sync=t[:20],
        action=t[20:],
        carrier_free=t[:32],
        movement=np.r_[t, c[16:]],
        tempo_cues=np.r_[t, c],
        play=np.r_[t, c, groups["response"]],
    ).items():
        scope[key] = np.r_[shared, cols]
    exchange = {
        name: (groups[key], features[name].astype("f"))
        for name, key in [("peer", "response"), ("back", "response"), ("swap", "space"), ("away", "space")]
    }
    return fixed, shared, scope, exchange


def offsets(x, y, train, test, shared, scope, controls):
    # One joint Newton score update per feature block about the fitted
    # current-state logistic model. Include the nuisance-design shift
    # when computing a historical adjustment. No forecast trained on the
    # held labels is used as an offset during fitting.
    ridge = 100.0
    beta = solve(x[train, : len(shared)], y[train], np.ones(train.sum()), ridge)
    tx = x[train]
    p = expit(tx[:, : len(shared)] @ beta[:-1] + beta[-1])
    step = p * (1 - p)
    product = tx.T @ (step[:, None] * tx)
    g = tx.T @ (y[train] - p)
    g[shared] -= ridge * beta[:-1]
    # Profile out the free intercept.
    center = tx.T @ step / step.sum()
    residual = (y[train] - p).sum()
    g -= center * residual
    curvature = product - step.sum() * np.outer(center, center)
    penalty = np.full(len(g), 180.0)
    penalty[shared] = ridge
    curvature += np.diag(penalty)
    update = {}
    for name, cols in scope.items():
        delta = np.linalg.solve(curvature[np.ix_(cols, cols)], g[cols])
        estimate = (x[test][:, cols] - center[cols]) @ delta + residual / step.sum()
        update[name] = estimate
        if name == "full":
            for key, (idx, swap) in controls.items():
                update[key] = estimate + (swap - x[test][:, idx]) @ delta[idx]
    return update


def fit(z, split):
    import time

    begin = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    group = z["frame"].series.to_numpy()
    raw, shared, scope, exchange = feature_matrix(z)
    resolved = z["target"] > 0
    plant = z["target"] == 1
    ends = z["target"] >= 2
    conditions = [(z["left"] > 15, resolved), (resolved, plant), (ends, z["y"]), (z["r"] >= 0, z["y"])]
    results = {}
    for k, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not (a & b).any() and not set(group[a]) & set(group[b])
        mean = raw[a].mean(0)
        sd = raw[a].std(0).clip(0.08)
        x = np.clip((raw - mean) / sd, -5, 5).astype("f")
        controls = {key: (idx, ((v[b] - mean[idx]) / sd[idx]).clip(-5, 5)) for key, (idx, v) in exchange.items()}
        for task, (mask, y) in enumerate(conditions):
            correction = offsets(x, y, a & mask, b, shared, scope, controls)
            for name, delta in correction.items():
                if name not in results:
                    results[name] = np.full((use.sum(), 4), np.nan)
                results[name][b[use], task] = delta
        if k % 25 == 0:
            print(split, k, round(time.perf_counter() - begin, 1), flush=True)
    assert all(np.isfinite(v).all() for v in results.values())
    np.savez_compressed(path(split), r=z["r"][use], **results)


def adjust(p, delta):
    # Exponential tilt for a binary conditional preserving exact zeros.
    p = p.clip(0, 1)
    factor = np.exp(np.clip(delta, -4, 4))
    return p * factor / (1 - p + p * factor)


def direction(law, delta):
    event = law[:, 1:].sum(1)
    finish = law[:, 2:].sum(1)
    q = adjust(event, delta[:, 0])
    plant = adjust(law[:, 1] / event.clip(min=1e-12), delta[:, 1])
    won = adjust(law[:, 3] / finish.clip(min=1e-12), delta[:, 2])
    return np.c_[1 - q, q * plant, q * (1 - plant) * (1 - won), q * (1 - plant) * won]


def predict(split, policy):
    with np.load(path(split)) as f:
        info = dict(f)
    r = info.pop("r")
    with np.load(OUT / f"larchearly-{split}-pred-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        init = f["joint_" + policy]
    q0 = init @ LINK
    y0 = init @ WIN
    values = np.c_[init[:, 1], init[:, 3]] / q0[:, :2].clip(min=1e-10)
    win = {"larch": y0}
    flow = {"larch": q0}
    for key, d in info.items():
        for size, suffix in [(0.5, ""), (1.0, "_one")]:
            name = key + suffix
            q = direction(q0, d * size)
            flow[name] = q
            p = adjust(y0, size * d[:, 3])
            v = (q[:, :2] * values).sum(1) + q[:, 3]
            win[name] = p
            win["resolve_" + name] = v
            win["blend_" + name] = (p + v) / 2
    # Fixed half-logit combination of marginal tempo and cue
    # corrections. This and holding plant fixed were selected after
    # inspecting development results. They do not constitute confirmation.
    for key, d in dict(
        combo=info["pace"] + info["cue"],
        single=info["tempo_cues"],
        squad=info["team"] + info["cue"],
        quiet=info["pace"] + info["loss"],
        fast=info["pace"] + info["sound"],
    ).items():
        flow[key] = direction(q0, 0.5 * d)
        flow[key + "_time"] = direction(q0, 0.5 * d * [1, 0, 0, 0])
        flow[key + "_timeplant"] = direction(q0, 0.5 * d * [1, 1, 0, 0])
        for label in (key, key + "_time", key + "_timeplant"):
            law = flow[label]
            win["resolve_" + label] = (law[:, :2] * values).sum(1) + law[:, 3]
    for key in ("full", "prior", "combo"):
        before = flow[key]
        after = before * ((1 - q0[:, 1:2]) / (1 - before[:, 1:2]).clip(min=1e-10))
        after[:, 1] = q0[:, 1]
        flow[key + "_hold"] = after
        win["resolve_" + key + "_hold"] = (after[:, :2] * values).sum(1) + after[:, 3]
    for law in flow.values():
        np.testing.assert_allclose(law.sum(1), 1, atol=1e-7)
        assert law.min() >= -1e-9
    for v in win.values():
        assert np.isfinite(v).all() and v.min() >= -1e-8 and v.max() <= 1 + 1e-8
    return r, flow, win


def grade(z, split, policy):
    r, flow, win = predict(split, policy)
    idx = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(z["r"][idx], r)
    frame = z["frame"].iloc[idx].reset_index(drop=True)
    first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
    wt = "round" if policy == "review" else "clock"
    y = z["y"][idx]
    target = np.eye(4)[z["target"][idx]]
    with np.load(OUT / f"larchearly-{split}-pred-local.npz") as f:
        original = f["joint_" + policy]
    div = original @ LINK

    def project(law):
        # Keep the conditional winning probabilities within each
        # continuation / plant branch. Only redistribute its mass.
        return original * (law / div.clip(min=1e-10))[:, COL]

    choices = ["larch", "pace", "cue", "single", "combo", "full", "peer", "back", "swap", "prior_hold", "full_hold"]
    joint = {k: project(flow[k]) for k in choices}
    for key in choices:
        np.testing.assert_allclose(joint[key] @ LINK, flow[key], atol=1e-7)
        if key != "larch":
            np.testing.assert_allclose(joint[key] @ WIN, win["resolve_" + key], atol=1e-7)
    np.savez_compressed(
        OUT / f"marshearly-{split}-{policy}-local.npz",
        r=r,
        **joint,
        **{"resolution_" + k: flow[k] for k in choices},
        **{"win_" + k: v @ WIN for k, v in joint.items()},
    )
    rows = []

    def emit(scope, sel, mode, task, law, truth, pairs):
        sub = frame.iloc[sel]
        w = weights(sub) if mode == "round" else np.full(len(sub), 1 / len(sub))
        keys = {k for pair in pairs for k in pair}
        losses = {k: ((law[k][sel] - truth[sel]) ** 2).reshape(len(sub), -1).sum(1) for k in keys}
        x = np.column_stack([losses[a] for a, b in pairs])
        v = np.column_stack([losses[b] for a, b in pairs])
        difference = x - v
        stats = intervals(sub, w, difference)
        stats.update(base=w @ x, score=w @ v, gain=w @ difference)
        if scope == "all":
            evt = intervals(sub.assign(series=sub.event), w, difference)
            stats.update(event_low=evt["series_low"], event_high=evt["series_high"])
        for i, (ref, name) in enumerate(pairs):
            cal = {}
            if truth.ndim == 1:
                cal = dict(observed=w @ truth[sel], before=w @ law[ref][sel], after=w @ law[name][sel])
            rows.append(
                dict(
                    split=split,
                    policy=policy,
                    scope=scope,
                    weighting=mode,
                    n=len(sub),
                    task=task,
                    ref=ref,
                    model=name,
                    **cal,
                    **{k: data[i] for k, data in stats.items()},
                )
            )

    compact = [("larch", k) for k in choices[1:]] + [
        ("pace", "combo"),
        ("cue", "combo"),
        ("peer", "full"),
        ("back", "full"),
    ]
    detail = compact + [
        (k, "combo") for k in ("single", "fast", "quiet", "squad", "combo_time", "combo_timeplant", "combo_hold")
    ]
    detail += [
        ("team", "sync"),
        ("sync", "pace"),
        ("carrier_free", "pace"),
        ("prior", "full"),
        ("swap", "full"),
        ("away", "full"),
        ("tempo_cues", "play"),
        ("movement", "tempo_cues"),
        ("prior_cues", "cue"),
    ]
    detail = list(dict.fromkeys(detail + [("larch", k) for k in flow if k != "larch"]))

    def resolved(key):
        return key if key == "larch" else "resolve_" + key

    for scope, sel in dict(all=r >= 0, first=first, prefix30=frame.seconds.to_numpy() <= 30).items():
        mode = wt if scope == "all" else "round"
        pairs = detail if scope == "all" else compact
        emit(scope, sel, mode, "resolution", flow, target, pairs)
        emit(scope, sel, mode, "joint", joint, np.eye(6)[z["joint"][idx]], compact)
        chosen = [(resolved(a), resolved(b)) for a, b in pairs]
        chosen.extend([("larch", k) for k in ["pace", "cue", "full", "prior", "tempo_cues", "blend_full"]])
        emit(scope, sel, mode, "win", win, y, chosen)
        for label, ids in [("plant", [1]), ("end", [2, 3]), ("resolved", [1, 2, 3])]:
            emit(
                scope, sel, mode, label, {k: v[:, ids].sum(1) for k, v in flow.items()}, target[:, ids].sum(1), compact
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.split or not args.score:
        z = inputs()
        if args.split:
            fit(z, args.split)
            return
        for split in SPLITS:
            fit(z, split)
    else:
        t = read()
        frame = development()[0].iloc[t["r"]].reset_index(drop=True)
        target = t["y15"] - (t["y15"] >= 2)
        y = frame.win.to_numpy(int)
        z = dict(frame=frame, r=t["r"], y=y, target=target, joint=np.where(target < 2, 2 * target + y, 2 + target))
    report = pd.DataFrame([row for s in SPLITS for policy in ("clock", "review") for row in grade(z, s, policy)])
    report.to_csv(OUT / "marshearly.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
