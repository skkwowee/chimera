"""Prospective replacement of a C4 carrier at a preplant clock.

The holder and at least one other T must be alive at the pause. Classify
the FIRST drop in 320 ticks before plant as a living release or carrier
death. Include holder deaths exactly at round end with no drop message
as unresolved deaths. Each cause splits according to whether a different
T is the first confirmed picker before the next drop, plant or end and
alive at +5s or earlier round end. This requires survival, not continued
possession. Same-player pickup and unrecovered drops remain negatives.
Weapon/health poses, inventory and angles all end at the original pause.

Joint scores five mutually exclusive outcomes. Named gives each cause
and receiver combination a separate slot, plus one unresolved category.
Rankers are fitted only on actual surviving replacements in the training
fold. Held conditional identity is diagnostic only. Alerts score the most
probable exact receiver on the first threshold crossing per round for
that cause. Correct alerts require the cause, identity and survival.
Drop64 and pickup64 are lead counts >=1s before the respective event.

Geometry includes current positions, nav distances, clock, health,
speed, C4 state and opponent range. Motion adds projected interception
and mutual alignment. Full adds combat exposure, discharge, step, aim
and candidate danger. Lag shifts movement links back 1s, wrong rotates
them among other living Ts. History adds sampled C4 possession, draw,
last turn and open teammate links. Wake uses held Wake death forecasts
for the holder in place of direct carrier death risk conditional on no
living release. It retains the estimated within-death recovery odds.
Peer substitutes other Ts' mean risk. Current combines History with Wake.
Wake death risk also includes some post-plant deaths, an approximation.

Round value compares direct fit with averaging conditional logits after
converting each to probability. Status uses disruption only. Priced
models also condition on viable replacement, marginalized at inference.
Watch is the fixed held Wake clock score. Its overlays add differences
from direct or from status (pick), clipped to feasible winner bounds.
Replace centers death-recovery probability at fold-training rate by
cause and current other T count, with 20-observation shrinkage. Price
this difference within death cases. Either also prices living releases.

Strict development exclusions by series, both teams, tournament and map.
Equal clock weights, paired series intervals at fixed held scores.
Thresholds, alternatives and comparisons are exploratory. Descriptive
win rates conditioned on observed events are not causal estimates.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from havenbomb16 import logistic
from history16 import OUT, development
from islegrid16 import FILE
from leanwarn16 import first
from passagegrid16 import read
from scipy.optimize import minimize
from scipy.special import softmax
from shoalgap16 import estimates
from tarnroute16 import unit
from triggerrank16 import fit


def data():
    d, h = development()[:2]
    t = read()
    with np.load(FILE) as f:
        r = f["r"]
        np.testing.assert_array_equal(r, t["r"])
        carry = f["carry"]
        live = h[r, -1, :, 5] > 0
        use = np.flatnonzero(carry.any(1) & (live[:, :5].sum(1) > 1))
        actor = carry[use].argmax(1)
        tick = f["tick"][use]
        tr, te = f["strict_train"][:, use], f["strict_test"][:, use]
    s = r[use]
    frame = d.iloc[s].reset_index(drop=True)
    n = len(s)
    picked = np.full(n, -1, int)
    lead = np.full(n, 999, int)
    delay = lead.copy()
    drop = np.zeros(n, int)
    tie = np.zeros(n, bool)
    valid = np.zeros(n, bool)
    plant = t["delay"][use] * 64
    end = t["remaining"][use]
    dead = np.load(OUT / "outcomes-local.npz")["when"][s]
    row = np.arange(n)
    for (series, demo), idx in frame.groupby(["series", "demo"]).indices.items():
        ev = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        if not len(ev):
            continue
        dt = ev[None, :, 1] - 64 * frame.seconds.to_numpy(int)[idx, None]
        trial = (
            (frame["round"].to_numpy()[idx, None] == ev[None, :, 0]) & (dt > 0) & (dt <= 320) & (dt < plant[idx, None])
        )
        a = np.flatnonzero(trial.any(1))
        b = np.where(trial, dt, 999)[a].argmin(1)
        i = idx[a]
        _, _, who, died, wait, player, tied, remaining = ev[b].T
        lead[i] = dt[a, b]
        np.testing.assert_array_equal(end[i], lead[i] + remaining)
        assert (actor[i] == who).all()
        drop[i] = 1 + died
        tie[i] = tied > 0
        picked[i] = player
        delay[i] = np.where(wait > 0, lead[i] + wait, 999)
    # Match exact drop actor/tick against the independently parsed inventory audit.
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    for kind, key in enumerate(("tossgrid", "recovergrid"), 1):
        with np.load(OUT / f"{key}-local.npz") as f:
            lookup = {
                (g, a, c): (p, w, confirmed)
                for g, a, c, p, w, confirmed in zip(
                    group[f["r"]], f["tick"], f["who"], f["picker"], f["wait"], f["confirmed"], strict=True
                )
            }
        for i in np.flatnonzero(drop == kind):
            result = lookup.get((group[s[i]], tick[i] + lead[i], actor[i]))
            if result is not None:
                p, w, conf = result
                assert p == picked[i]
                valid[i] = conf
    death = dead[row, actor]
    assert (death[drop == 2] == lead[drop == 2]).all()
    assert not ((drop == 1) & (death == lead)).any()
    terminal = (death > 0) & (death < plant) & (drop == 0)
    np.testing.assert_array_equal(death[terminal], end[terminal])
    drop[terminal] = 2
    lead[terminal] = death[terminal]
    picked_by = (delay <= 320) & (picked >= 0) & (picked != actor) & ~tie
    assert (delay[picked_by] < plant[picked_by]).all()
    alive = dead[row, picked] == 0
    good = picked_by & alive & valid
    free = live[use, :5].copy()
    free[row, actor] = False
    assert free[row[good], picked[good]].all()
    y = np.where(drop == 0, 0, drop * 2 - 1 + good)
    print("events", len(s), np.bincount(y), flush=True)
    for kind in (1, 2):
        a = drop == kind
        print(
            "kind",
            kind,
            a.sum(),
            tie[a].sum(),
            picked_by[a].sum(),
            (picked_by & ~valid & a).sum(),
            good[a].sum(),
            flush=True,
        )
    print("terminal", terminal.sum(), flush=True)
    return dict(
        d=d,
        h=h,
        r=r,
        s=s,
        u=use,
        frame=frame,
        c=actor,
        tick=tick,
        tr=tr,
        te=te,
        live=live[use],
        free=free,
        drop=drop,
        tie=tie,
        picked_by=picked_by,
        valid=valid,
        good=good,
        p=picked,
        y=y,
        lead=lead,
        delay=delay,
        death=death,
        plant=plant,
        terminal=terminal,
    )


def design(z):
    n = len(z["c"])
    row = np.arange(n)
    c = z["c"]
    free = z["free"]
    u = z["u"]
    s = z["s"]
    h = z["h"][s, -5:]
    now = h[:, -1]
    peer = rotate(np.c_[free, z["live"][:, 5:]])[:, :5]
    with np.load(OUT / "wakeroute-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        route = f["open"][u, :, -1]
    focus = route[row, :, c].argmin(1)
    access = np.exp(-route[row, focus] / 800) * z["live"]
    with np.load(FILE) as f:
        st = f["base"][u].reshape(n, 10, 5, -1)
        fire = f["cue"][u].reshape(n, 10, 5, -1)
        front = f["front"][u].reshape(n, 10, 5, -1)
    with np.load(OUT / "umberline-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        opened = f["probe"][u].reshape(n, 10, 5, -1)
    with np.load(OUT / "quaygrid-local.npz") as f:
        c4 = f["x"][u, c]
    pos = now[:, :, :3]
    gap = np.linalg.norm(pos[:, :5] - pos[row, c, None], axis=2)
    graph = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[s, -1, :5, c, 3]
    threat = (st[:, :, :, 0] * st[:, :, :, 3]).max(2)
    range0 = st[:, :, :, 0].max(2)
    pressure = opened[:, :, :, 16].max(2)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[s, :, :5, :5]
    np.testing.assert_allclose(pose[:, -1], now[:, :5, :5])
    chi = np.exp(-gap / 280)
    close = chi * free
    direct = np.stack(
        [
            gap.clip(max=2500) / 1000,
            chi,
            np.exp(-gap / 100),
            np.exp(-graph / 400),
            access[:, :5],
            now[:, :5, 5] / 100,
            now[:, :5, 7] / 5000,
            range0[:, :5],
        ],
        axis=2,
    )

    def motion(k):
        loc = pose[:, k, :, :3]
        yaw = np.deg2rad(pose[:, k, :, 3])
        face = np.stack([np.cos(yaw), np.sin(yaw)], 2)
        stride = loc - pose[:, k - 4, :, :3]
        delta = loc - loc[row, c, None]
        p = delta + 0.75 * (stride - stride[row, c, None])
        aim = (unit(delta[:, :, :2]) * face[row, c, None]).sum(2)
        respond = (-unit(delta[:, :, :2]) * face).sum(2)
        ahead = p[:, :, :2] - 180 * face[row, c, None]
        align = np.exp(7 * (aim - 1))
        intercept = np.exp(-np.linalg.norm(ahead, axis=2) / 160)
        through = np.exp(-np.linalg.norm(p, axis=2) / 250)
        # Was the holder just turning to the candidate?
        turn = align - np.exp(
            7
            * (
                (
                    unit(delta[:, :, :2])
                    * np.stack(
                        [np.cos(np.deg2rad(pose[row, k - 4, c, 3])), np.sin(np.deg2rad(pose[row, k - 4, c, 3]))], 1
                    )[:, None]
                ).sum(2)
                - 1
            )
        )
        return np.stack([align, np.exp(7 * (respond - 1)), aim * respond, intercept, through, turn], axis=2)

    step = motion(-1)
    earlier = motion(-9)
    rival = np.stack([pressure[:, :5], threat[:, :5], fire[:, :5, :, 0].max(2), st[:, :5, :, 10].max(2)], 2)
    risk = np.c_[
        st[row, c][:, :, [9, 10, 13, 15, 16, 24]].max(1),
        fire[row, c][:, :, [0, 1, 6, 7, 8]].max(1),
        threat[row, c],
        pressure[row, c],
        front[row, c, :, :4].max((1, 2)),
        opened[row, c, :, 6].max(1),
        np.exp(-route[row, focus, c] / 500) * pressure[row, c],
        (close * pressure[:, :5]).max(1),
    ]
    speed = np.linalg.norm(np.diff(h[row, :, c, :3], axis=1), axis=2) / 125
    state = np.c_[
        z["frame"].seconds / 115,
        z["live"].reshape(n, 2, 5).sum(2),
        access[row, c],
        access[:, :5].sum(1),
        access[:, 5:].sum(1),
        range0[row, c],
        now[row, c, 5] / 100,
        now[row, c, 7] / 5000,
        c4[:, [0, 3, 9]],
        speed[:, -1],
        speed.mean(1),
        np.sin(np.deg2rad(now[row, c, 4])),
        close.max(1),
        close.sum(1),
        (np.exp(-graph / 400) * free).max(1),
    ]
    forms = {"geometry": (state, direct)}
    for key, m in [("motion", step), ("lag", earlier), ("wrong", step[row[:, None], peer]), ("full", step)]:
        parts = m * close[:, :, None]
        x = np.c_[state, parts.max(1), parts.sum(1)]
        if key != "motion":
            x = np.c_[x, risk]
            m = np.concatenate([m, rival], 2)
        forms[key] = (x, np.concatenate([direct, m], 2))
    # Temporal possession and last-moment arm/turn interactions.
    prior = np.load(OUT / "inventory-local.npy", mmap_mode="r")[s, :, :5, 0] > 0
    held = prior[row, :, c]
    assert held[:, -1].all()
    clear = np.load(OUT / "sight-local.npy", mmap_mode="r")[s, -1, c, :5].any(2)
    old = prior[:, :-1].any(1)
    alignment = step[:, :, 0]
    yaw_change = (pose[row, -1, c, 3] - pose[row, -3, c, 3] + 180) % 360 - 180
    forward = np.exp(-np.abs(yaw_change) / 20)
    points = clear * close * alignment
    extra = np.stack([old, clear, points, points * forward[:, None], points * c4[:, 0, None]], 2)
    base, links = forms["full"]
    gun0 = np.load(OUT / "readystate-local.npy", mmap_mode="r")[s, :, c, 0]
    aim = abs(pose[row, -1, c, 4])
    gear = np.c_[
        held.mean(1),
        held[:, -2],
        held[:, -5],
        (old & free).sum(1),
        gun0[:, -1] >= 4,
        gun0[:, -1] != gun0[:, -2],
        aim / 90,
        aim > 22,
        forward,
        points.max(1),
        points.max(1) * c4[:, 0],
        c4[:, 1:3],
    ]
    forms["history"] = (np.c_[base, gear], np.concatenate([links, extra], 2))
    with np.load(OUT / "breachfield-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        win = np.c_[f["state"][u], f["route"][u], risk, close.max(1), close.sum(1), c4[:, [0, 3, 9]]]
    return forms, win


def train(x, y, test):
    mu = x.mean(0)
    sd = x.std(0).clip(0.06)
    a = np.c_[np.ones(len(x)), ((x - mu) / sd).clip(-5, 5)]
    b = np.c_[np.ones(len(test)), ((test - mu) / sd).clip(-5, 5)]
    prior = np.log((y.sum(0) + 0.5) / (len(y) + 2.5))
    reg = np.eye(a.shape[1]) * 80
    reg[0, 0] = 0
    pre = np.linalg.inv(np.linalg.cholesky(0.025 * (a.T @ a) + reg)).T
    z = a @ pre
    target = z.T @ y
    penalty = pre.T @ reg @ pre

    def loss(u):
        w = u.reshape(-1, 5)
        v = np.exp(z @ w + prior)
        den = v.sum(1)
        val = np.log(den).sum() - np.sum(w * target) + 0.5 * np.sum(w * (penalty @ w))
        grad = z.T @ (v / den[:, None]) - target + penalty @ w
        return val, grad.ravel()

    ans = minimize(loss, np.zeros(target.size), jac=True, method="L-BFGS-B", options={"ftol": 1e-9, "maxiter": 160})
    assert ans.success, ans.message
    return softmax((b @ pre) @ ans.x.reshape(-1, 5) + prior, axis=1)


def predict(z, forms, win):
    n = len(z["c"])
    labels = np.eye(5)[z["y"]]
    pick = np.eye(5)[z["p"]] * z["good"][:, None]
    y = z["frame"].win.to_numpy(float)
    live = z["free"]
    assert not pick[~live].any()
    probs = {k: np.zeros_like(labels) for k in forms}
    rank = {k: np.zeros((n, 2, 5)) for k in forms}
    freq = np.zeros((n, 2))
    counts = z["free"].sum(1)
    value = {k: np.zeros_like(labels) for k in ("direct", "status", "priced")}
    assert (z["te"].sum(0) == 1).all()
    drop = np.eye(3)[[0, 1, 1, 2, 2]][:, 1:]
    identity = np.eye(5)[:, 1:]
    for f, (a, b) in enumerate(zip(z["tr"], z["te"], strict=True)):
        if not b.any():
            continue
        for name, (x, links) in forms.items():
            probs[name][b] = train(x[a], labels[a], x[b])
            for mode, cls in enumerate((2, 4)):
                mask = a & (z["y"] == cls)
                coef = fit(links[mask], live[mask], pick[mask])
                rank[name][b, mode] = softmax(np.where(live[b], links[b] @ coef, -np.inf), axis=1)
        for cls in [1, 2]:
            pool = a & (z["drop"] == cls)
            rate = z["good"][pool].mean()
            for count in range(1, 5):
                keep = pool & (counts == count)
                freq[b & (counts == count), cls - 1] = (z["good"][keep].sum() + 20 * rate) / (keep.sum() + 20)
        value["direct"][b] = logistic(win[a], y[a, None], win[b])
        for name, scenario in [("status", drop), ("priced", identity)]:
            xt = np.c_[np.repeat(win[b], 5, axis=0), np.tile(scenario, (b.sum(), 1))]
            value[name][b] = logistic(np.c_[win[a], scenario[z["y"][a]]], y[a, None], xt).reshape(-1, 5)
        if f % 10 == 0:
            print("fold", f, flush=True)
    for name, p in probs.items():
        np.testing.assert_allclose(p.sum(1), 1)
        np.testing.assert_allclose(rank[name].sum(2), 1)
    with np.load(OUT / "wakeflow-strict-clock-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        joint = f["watch"][z["u"]]
    incumbent = joint[:, 1::2].sum(1)

    def shift(change):
        return (incumbent + change).clip(joint[:, 5], 1 - joint[:, 4])

    direct = value["direct"][:, 0]
    wins = dict(direct=direct, watch=incumbent)
    for key, law in probs.items():
        wins[key] = (value["priced"] * law).sum(1)
        wins["watch_" + key] = shift(wins[key] - direct)
    wins["status"] = (value["status"] * probs["full"]).sum(1)
    wins["watch_status"] = shift(wins["status"] - direct)
    wins["watch_pick"] = shift(wins["full"] - wins["status"])
    with np.load(OUT / "wakesite-strict-fate-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        risk = 0.5 * (f["actor"][z["u"], :5, 1] + f["fate"][z["u"], :5, 0])
    assert np.all((risk >= 0) & (risk <= 1))
    row = np.arange(n)
    chosen = risk[row, z["c"]]
    other = (risk * z["free"]).sum(1) / counts
    # Wake death is broader than carrier loss. Gate by estimated
    # probability of not releasing live, then redistribute only
    # death versus unchanged probabilities, preserving release odds.
    for name, h in [("wake", chosen), ("peer", other), ("current", chosen)]:
        base = "history" if name == "current" else "full"
        p = probs[base]
        q = p.copy()
        q[:, 0] = (1 - h) * (p[:, 0] + p[:, 3:].sum(1))
        q[:, 3:] = (p[:, 0] + p[:, 3:].sum(1))[:, None] * h[:, None] * p[:, 3:] / p[:, 3:].sum(1, keepdims=True)
        probs[name] = q
        rank[name] = rank[base]
        wins["watch_" + name] = shift((value["priced"] * q).sum(1) - direct)
    for name in ("full", "wake", "peer", "geometry", "wrong", "current"):
        p = probs[name]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        # Reprice survival only relative to training recovery rate
        # given disruption type and count of other living Ts.
        diff = p[:, [2, 4]] - freq * (p[:, [1, 3]] + p[:, [2, 4]])
        delta = diff * (value["priced"][:, [2, 4]] - value["priced"][:, [1, 3]])
        wins["replace_" + name] = shift(delta[:, 1])
        wins["either_" + name] = shift(delta.sum(1))
    return probs, rank, wins


def report(z, probs, rank, wins):
    y = z["y"]
    truth = np.eye(5)[y]
    frame = z["frame"]
    rows = []
    free = z["free"]
    eligible = free.sum(1) > 1
    name_alive = np.eye(5)[z["p"]] * z["good"][:, None]
    levels = ["none", "other_live", "live_transfer", "other_death", "death_recovery"]
    for j, key in enumerate(levels):
        a = y == j
        rows.append(
            dict(
                section="counts",
                target=key,
                n=a.sum(),
                rate=a.mean(),
                series=frame.series[a].nunique(),
                pickups=z["picked_by"][a].sum(),
                surviving=z["good"][a].sum(),
                terminal=z["terminal"][a].sum(),
                win=frame.win[a].mean(),
                plant=(z["plant"][a] <= 320).sum(),
            )
        )
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    orig = first(y >= 0, group, z["tick"])
    scopes = dict(
        all=np.ones(len(y), bool),
        first=np.isin(np.arange(len(y)), orig),
        multiple=eligible,
        late=frame.seconds.to_numpy() >= 60,
    )
    pairs = [
        ("geometry", "motion"),
        ("motion", "full"),
        ("geometry", "full"),
        ("lag", "full"),
        ("wrong", "full"),
        ("full", "wake"),
        ("peer", "wake"),
        ("full", "history"),
        ("wake", "current"),
    ]

    def score(target, truth, ps, contrasts=pairs, always=None):
        for scope, mask in scopes.items():
            if always is not None:
                mask = mask & always
            if not mask.any():
                continue
            if scope not in ("all", "multiple") and target not in ("round", "joint", "named"):
                continue
            loss = {k: np.square(v[mask] - truth[mask]).sum(1) for k, v in ps.items()}
            g = np.column_stack([loss[a] - loss[b] for a, b in contrasts])
            ci, n, up = estimates(frame.loc[mask], g)
            for h, (a, b) in enumerate(contrasts):
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        target=target,
                        n=mask.sum(),
                        series=n,
                        base=a,
                        model=b,
                        rate=truth[mask].mean() if truth.shape[1] == 1 else None,
                        mean=ps[b][mask].mean() if truth.shape[1] == 1 else None,
                        reference=loss[a].mean(),
                        brier=loss[b].mean(),
                        gain=g[:, h].mean(),
                        up=up[h],
                        low=ci[0, h],
                        high=ci[1, h],
                    )
                )

    score("joint", truth, probs)
    for key, ix in dict(live=[1, 2], death=[3, 4], transfer=[2], recover=[4], stranded=[3]).items():
        score(key, truth[:, ix].sum(1, keepdims=True), {k: p[:, ix].sum(1, keepdims=True) for k, p in probs.items()})
    named = {}
    for name, p in probs.items():
        links = (p[:, [2, 4], None] * rank[name]).reshape(len(y), 10)
        named[name] = np.c_[links, 1 - links.sum(1)]
    target = np.c_[name_alive * (y[:, None] == 2), name_alive * (y[:, None] == 4), ~z["good"]]
    score("named", target, named)
    row = np.arange(len(y))
    for mode, cls in enumerate([2, 4]):
        use = y == cls
        key = levels[cls]
        pp = {k: v[:, mode] for k, v in rank.items()}
        score(key + "_who", name_alive, pp, pairs[:5] + [("full", "history")], use)
        raw = z["h"][z["s"], -1, :5, :3]
        gap = np.linalg.norm(raw - raw[row, z["c"], None], axis=2)
        top = {k: v.argmax(1) == z["p"] for k, v in pp.items()}
        top["nearest"] = np.where(free, gap, np.inf).argmin(1) == z["p"]
        for name, ok in top.items():
            for scope, m in (("all", use), ("multiple", use & eligible)):
                delta = ok[m].astype(float) - top["nearest"][m]
                ci, n, _ = estimates(frame.loc[m], delta[:, None])
                rows.append(
                    dict(
                        section="identity",
                        scope=scope,
                        target=key,
                        model=name,
                        n=m.sum(),
                        series=n,
                        hits=ok[m].sum(),
                        rate=ok[m].mean(),
                        gain=delta.mean(),
                        low=ci[0, 0],
                        high=ci[1, 0],
                    )
                )
        for name in ["geometry", "full", "wake", "current"]:
            risk = probs[name][:, cls, None] * pp[name]
            choice = risk.argmax(1)
            p = risk.max(1)
            for cut in [0.05, 0.10, 0.20] if mode == 0 else [0.01, 0.025, 0.05]:
                ids = first(p >= cut, group, z["tick"])
                if not len(ids):
                    continue
                success = use & (choice == z["p"])
                ok = ids[success[ids]]
                ci, n, _ = estimates(frame.iloc[ids], success[ids, None].astype(float))
                rows.append(
                    dict(
                        section="calls",
                        target=key,
                        model=name,
                        n=len(ids),
                        threshold=cut,
                        series=n,
                        hits=len(ok),
                        rate=success[ids].mean(),
                        mean=p[ids].mean(),
                        low=ci[0, 0],
                        high=ci[1, 0],
                        false=len(ids) - len(ok),
                        other=(use[ids] & ~success[ids]).sum(),
                        drop64=(z["lead"][ok] >= 64).sum(),
                        pickup64=(z["delay"][ok] >= 64).sum(),
                        median=np.median(z["delay"][ok]) if len(ok) else None,
                    )
                )
                if name == "current" and cut in (0.025, 0.2):
                    for a in (ok, ids[~success[ids]]):
                        if len(a):
                            i = a[p[a].argmax()]
                            print(
                                frame.iloc[i][["series", "demo", "round"]].to_dict(),
                                z["tick"][i],
                                z["c"][i],
                                choice[i],
                                p[i],
                                z["lead"][i],
                                z["delay"][i],
                                y[i],
                                z["p"][i],
                            )
    tests = [
        ("direct", "full"),
        ("status", "full"),
        ("watch", "watch_full"),
        ("watch", "watch_pick"),
        ("watch", "watch_current"),
        ("watch", "replace_current"),
        ("watch", "watch_wake"),
        ("watch_peer", "watch_wake"),
        ("watch", "replace_full"),
        ("watch", "replace_wake"),
        ("replace_peer", "replace_wake"),
        ("watch", "either_wake"),
        ("either_wrong", "either_wake"),
        ("either_geometry", "either_wake"),
    ]
    score("round", frame.win.to_numpy()[:, None], {k: v[:, None] for k, v in wins.items()}, tests)
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "yarncarry.csv", index=False, float_format="%.9f")
    print(
        result.loc[
            (result.scope == "all")
            & (result.section == "score")
            & result.target.isin(["joint", "named", "round", "recover"])
            & result.base.isin(["geometry", "full", "watch", "direct", "peer", "wake"]),
            ["target", "base", "model", "reference", "brier", "gain", "low", "high"],
        ]
        .round(7)
        .to_string(index=False)
    )
    print(
        result.loc[
            (result.section == "calls") & result.model.eq("current"),
            ["target", "threshold", "n", "hits", "rate", "mean", "drop64", "pickup64"],
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    z = data()
    report(z, *predict(z, *design(z)))
