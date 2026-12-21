"""Exact first opposing firearm damage labels and cutoff-only severity forecasts.

Replay-only development study. player_hurt.dmg_health includes overkill.
Recover health removed from pre-hit health and the event's health remaining.
Aggregate simultaneous shotgun pellets for one shooter, victim and tick.

Fit a conditional severity model on first-hit links in training only.
Score the observed first links to measure conditional prediction, then
integrate over the fixed 51-way held-out posterior on every preplant
clock. First-tick ties share unit mass. The lethal win branch uses only
predicted probabilities at inference. For wins give equal weight to
series and rounds as in edgevalue16. Severity uses equal snapshot mass.

Run with no arguments. For optional parallel preparation use arguments
SHARD TOTAL to extract one subset to local disk, then run normally.
"""

import sys

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from edgepath16 import draws
from edgevalue16 import impacts
from exactbridge16 import partners
from fireclock16 import GUNS, DemoParser, sources
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from leanforce16 import models
from order16 import weights
from scipy.special import expit

CACHE = OUT / "costhurt-local.npz"
FOLDER = OUT / "costhurt_local"
ALIASES = dict(
    m4a4="m4a1",
    m4a1s="m4a1_silencer",
    deserteagle="deagle",
    usps="usp_silencer",
    glock18="glock",
    galilar="galilar",
    dualberettas="elite",
    p2000="hkp2000",
    cz75auto="cz75a",
    r8revolver="revolver",
    ppbizon="bizon",
    mp5sd="mp5sd",
)


def extract(path, name, rows, expected, health):
    parser = DemoParser(str(path))
    b = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    tick = b[rows["round"].to_numpy() - 1, 0] + rows.seconds.to_numpy() * 64
    ev = parser.parse_event("player_hurt")
    ev = ev[ev.dmg_health > 0].sort_values(["tick", "health"], ascending=[True, False], kind="stable")
    active = ev.weapon.str.removeprefix("weapon_").isin(GUNS)
    need = ev.tick[active].to_numpy()
    choices = np.unique(np.r_[tick, b[:, 0], need - 1, need])
    frame = parser.parse_ticks(
        ["team_num", "health", "armor_value", "has_helmet", "active_weapon_name"], ticks=choices.tolist()
    )
    frame = frame[frame.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    n = len(rows)
    held = np.full((n, 10), "", dtype="U20")
    helmet = np.zeros_like(held, dtype=bool)
    armor = np.zeros_like(held, dtype=np.int16)
    pair = np.full((10, 10), -1)
    pair[I, J] = np.arange(50)
    matrix = np.zeros((n, 50), np.int16)
    actual = np.full(matrix.shape, "", dtype="U16")
    time, hp, raw, head, killed, count, prior_missing = [matrix.copy() for _ in range(7)]
    for rnd, ix in rows.groupby("round").indices.items():
        start, stop = b[rnd - 1]
        at = frame.loc[start]
        roster = [p for side in (2, 3) for p in sorted(at.index[(at.team_num == side) & (at.health > 0)])]
        assert len(roster) == 10
        state = frame.reindex(pd.MultiIndex.from_product([tick[ix], roster]))
        np.testing.assert_array_equal(state.health.to_numpy().reshape(-1, 10), health[ix])
        helmet[ix] = state.has_helmet.fillna(False).to_numpy(bool).reshape(-1, 10)
        armor[ix] = state.armor_value.to_numpy().reshape(-1, 10)
        names = state.active_weapon_name.fillna("").str.lower().str.replace("[^a-z0-9]", "", regex=True)
        held[ix] = names.replace(ALIASES).where(names.replace(ALIASES).isin(GUNS), "").to_numpy().reshape(-1, 10)
        ids = {str(k): i for i, k in enumerate(roster)}
        hurt = ev[(ev.tick > start) & (ev.tick <= stop)]
        last = {}
        hp_at = {}
        for h in hurt.itertuples():
            i, j = ids.get(str(h.attacker_steamid), -1), ids.get(str(h.user_steamid), -1)
            if j < 0:
                continue
            w = str(h.weapon).removeprefix("weapon_")
            pre = last.get(j, 100)
            last[j] = max(0, h.health)
            tag = (h.tick, j)
            prev = hp_at.get(tag)
            hp_at[tag] = last[j]
            if i < 0 or pair[i, j] < 0 or w not in GUNS:
                continue
            lag = h.tick - tick[ix]
            keep = (lag > 0) & (lag <= 192)
            if not keep.any():
                continue
            a = pair[i, j]
            q = ix[keep]
            q = q[(time[q, a] == 0) | (time[q, a] == h.tick - tick[q])]
            if not len(q):
                continue
            exact = prev if prev is not None else frame.health.get((h.tick - 1, roster[j]))
            if pd.isna(exact):
                prior_missing[q, a] = 1
                exact = pre
            loss = int(exact) - max(0, h.health)
            if not (0 < loss <= h.dmg_health + 1 and (not h.health or abs(loss - h.dmg_health) <= 1)):
                print("mismatch", name, rnd, loss, pre, exact, h.health, h.dmg_health, flush=True)
                prior_missing[q, a] = 2
            assert 0 <= loss <= 100
            hp[q, a] += loss
            raw[q, a] += h.dmg_health
            head[q, a] |= int(h.hitgroup == "head")
            killed[q, a] |= int(h.health <= 0)
            count[q, a] += 1
            time[q, a] = h.tick - tick[q]
            actual[q, a] = w
    check = np.where(time > 0, time, 193)
    np.testing.assert_array_equal(check, expected)
    return dict(
        held=held,
        helmet=helmet,
        armor=armor,
        hp=hp,
        raw=raw,
        head=head,
        killed=killed,
        actual=actual,
        time=check,
        count=count,
        prior_missing=prior_missing,
    )


def build(shard=0, total=1):
    d, h, *_ = development()
    y = np.load(OUT / "edgeboard-labels-local.npz")
    r = y["r"]
    rows = d.iloc[r].reset_index(drop=True)
    groups = rows.groupby(rows.series.astype(str) + "/" + rows.demo).indices
    paths = {k: p for p, k in sources() if k in groups}
    assert len(paths) == len(groups) == 83
    FOLDER.mkdir(exist_ok=True)
    items = []
    for n, (name, ix) in enumerate(groups.items()):
        if n % total != shard:
            continue
        key = FOLDER / (name.replace("/", "_") + ".npz")
        if not key.exists():
            result = extract(paths[name], name, rows.iloc[ix], y["time"][ix], h[r[ix], -1, :, 5])
            np.savez_compressed(key, r=r[ix], **result)
            print(n, len(ix), result["hp"].sum(), result["prior_missing"].sum(), flush=True)
        if total == 1:
            items.append(dict(np.load(key)))
    if total == 1:
        order = np.argsort(np.concatenate([z["r"] for z in items]))
        z = {k: np.concatenate([b[k] for b in items])[order] for k in items[0]}
        np.testing.assert_array_equal(r, z["r"])
        np.testing.assert_array_equal(y["time"], z["time"])
        np.savez_compressed(CACHE, **z)


def family(w):
    """Stable families. Replay event strings sometimes collapse M4 and USP variants."""
    return np.select(
        [
            w == "awp",
            np.isin(w, ["ssg08", "g3sg1", "scar20"]),
            w == "ak47",
            np.isin(w, ["m4a1", "m4a1_silencer"]),
            np.isin(w, ["sg556", "aug", "galilar", "famas"]),
            np.isin(w, ["deagle", "revolver"]),
            np.isin(w, ["cz75a", "usp_silencer", "hkp2000", "elite", "fiveseven", "p250", "tec9", "glock"]),
            w != "",
        ],
        [1, 2, 3, 4, 5, 6, 7, 8],
        default=0,
    ).astype(np.int8)


def features(h, z, c):
    r = c["r"]
    a = c["held"]
    fam = family(a)
    weapon = fam[:, I]
    current = h[r, -1]
    s = z["state"]
    vhp = s[..., 19]
    vest = c["armor"][:, J] > 0
    helm = c["helmet"][:, J]
    near = s[..., 0]

    def block(*cols):
        return np.stack(np.broadcast_arrays(*cols), axis=2).astype("f")

    health = block(1.0, vhp, vhp < 0.35, vhp < 0.2, vest, helm, s[..., 21], I < 5)
    firearms = block(
        *[3 * (weapon == j) for j in range(1, 9)],
        (a[:, I] == "m4a1_silencer"),
        s[..., 16],
        s[..., 20],
        (weapon == 4) & ~helm,
        (weapon == 1) * vhp,
        (weapon >= 6) * ~vest,
    )
    distance = block(near, near**2, near * (weapon >= 6), near * (weapon == 1), near * (weapon == 4))

    def angular(x):
        # Ray to eye height compared with a torso-height ray. Use the old
        # pose as a control. Neither measurement sees the future impact.
        eye = x[:, :, :3].copy()
        eye[..., 2] += 64 - 18 * x[..., 11]
        delta = eye[:, J] - eye[:, I]
        yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
        f = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)[:, I]

        def alignment():
            distance = np.linalg.norm(delta, axis=2).clip(min=1)
            cosine = ((delta * f).sum(2) / distance).clip(-1, 1)
            return np.exp(-np.degrees(np.arccos(cosine)) / 1.5)

        head = alignment()
        delta[..., 2] -= 19 - 4 * x[:, J, 11]
        chest = alignment()
        return block(head, chest, head - chest, s[..., 9] * (head - chest), s[..., 9] * head)

    signals = block(
        s[..., 2],
        s[..., 3],
        s[..., 9],
        s[..., 10],
        s[..., 13],
        s[..., 15],
        s[..., 22],
        s[..., 23],
        current[:, I, 11],
        current[:, J, 11],
        z["cue"][..., 2],
        z["cue"][..., 3],
        z["cue"][..., 4],
        z["cue"][..., 8],
        z["side"][..., 0],
    )
    arrays = []
    models = {}
    for k, m in [("health", health), ("weapon", firearms), ("range", distance), ("signals", signals)]:
        arrays.append(m)
        models[k] = np.arange(sum(t.shape[2] for t in arrays))
    width = len(models["signals"])
    for k, t in [("live", current), ("old", h[r, -3])]:
        ang = angular(t)
        arrays.append(ang)
        models[k] = np.r_[models["signals"], np.arange(width, width + ang.shape[2])]
        width += ang.shape[2]
    return np.concatenate(arrays, axis=2), models, weapon


def forecast(x, u, w):
    """Regularized fractional logit for HP/100 and ordinary head and kill logits."""
    out = np.zeros((x.shape[1], u.shape[1]))
    reg = np.full(len(out), 8.0)
    reg[0] = 0.001
    for k in range(u.shape[1]):
        beta = out[:, k]
        for _ in range(30):
            p = expit(x @ beta)
            grad = x.T @ (w * (u[:, k] - p)) - reg * beta
            if np.max(abs(grad)) < 1e-4:
                break
            h = x.T @ (x * (w * p * (1 - p))[:, None]) + np.diag(reg)
            update = np.linalg.solve(h, grad)
            beta += update / max(1, np.max(abs(update)) / 4)
        else:
            raise ValueError("severity model did not converge")
    return out


def win_design(d, h, z):
    pre, state, book, _ = models(d, h)
    r = z["r"]
    np.testing.assert_array_equal(np.where(pre)[0], r)
    x = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    with np.load(OUT / "pressgrid-local.npz") as a:
        g = dict(r=r, carrier=a["carrier"][r], live=a["live"][r])
    return x, impacts(z, g)


def branches(x, fx, y, t, a, b, full):
    train = np.einsum("nd,ndf->nf", t["y"][a], fx[a])
    baseline = fitlog(np.c_[x[a], train], y[a])
    k = x.shape[1]
    base = x[b] @ baseline.coef_[0, :k] + baseline.intercept_[0]
    logit = base[:, None] + fx[b] @ baseline.coef_[0, k:]
    return np.sum(full[b] * np.c_[expit(logit), expit(base)], 1)


def lethal(x, fx, y, t, a, b, dead):
    # Only the training branch uses realized hit identity and lethal state.
    sign = np.where(I < 5, 1.0, -1.0)
    event = np.einsum("nd,ndf->nf", t["y"][a], fx[a])
    killed = (t["y"][a] * dead[a]) @ sign
    model = fitlog(np.c_[x[a], event, 3 * killed], y[a])
    k = x.shape[1]
    base = x[b] @ model.coef_[0, :k] + model.intercept_[0]
    hurt = base[:, None] + fx[b] @ model.coef_[0, k:-1]
    fatal = hurt + 3 * sign * model.coef_[0, -1]
    return expit(base), expit(hurt), expit(fatal)


def train(d, h, n, z, t, c):
    r = z["r"]
    x, fx = win_design(d, h, z)
    full = np.load(OUT / "edgejoint-local.npz")
    np.testing.assert_array_equal(r, full["r"])
    full = full["full"]
    assert np.max(full[:, :50][~z["valid"]]) < 1.0e-7
    wins = d.win.to_numpy()[r]
    design, book, fam = features(h, z, c)
    truth = np.stack([c["hp"] / 100, c["head"], c["killed"]], 2)
    forecasts = {key: np.zeros_like(truth, dtype="f") for key in ["constant", *book]}
    roundwin = {key: np.full(len(r), np.nan) for key in ["edge", *forecasts]}
    scored = np.zeros(len(r), bool)
    q, k = np.where(t["top"])
    w = t["y"][q, k]
    training = design[q, k].astype(float)
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        assert not scored[b].any()
        scored[b] = True
        tr = a[q]
        response = truth[q[tr], k[tr]]
        base, nonfatal, fatal = lethal(x, fx, wins, t, a, b, c["killed"])
        roundwin["edge"][b] = branches(x, fx, wins, t, a, b, full)
        # Evaluate every live directed opportunity, including clocks with no hit.
        held = design[b].astype(float)
        for name, p in forecasts.items():
            if name == "constant":
                p[b] = np.average(response, weights=w[tr], axis=0)
            else:
                cols = book[name]
                beta = forecast(training[tr][:, cols], response, w[tr])
                p[b] = expit(held[:, :, cols] @ beta)
                p[b, :, 0] = np.minimum(p[b, :, 0], z["state"][b, :, 19])
            p[b] *= z["valid"][b, :, None]
            chance = nonfatal + p[b, :, 2] * (fatal - nonfatal)
            roundwin[name][b] = np.sum(chance * full[b, :50], 1) + base * full[b, 50]
        if it % 20 == 0:
            print("fit", it, flush=True)
    assert scored.all()
    ref = np.load(OUT / "edgevalue-strict-local.npz")
    np.testing.assert_array_equal(r, ref["r"])
    np.testing.assert_allclose(roundwin["edge"], ref["edge"], rtol=0, atol=1e-6)
    return forecasts, roundwin, full, truth, fam


def summary(d, r, scope, task, target, model, ref, y, p, baseline, w):
    # Probability MSE for head/kill/win, HP in squared units.
    new = (p - y) ** 2
    old = (baseline - y) ** 2
    delta = (old - new) * w
    row = dict(
        task=task,
        target=target,
        scope=scope,
        model=model,
        ref=ref,
        n=len(r),
        mass=w.sum(),
        actual=np.average(y, weights=w),
        forecast=np.average(p, weights=w),
        mse=np.average(new, weights=w),
        base=np.average(old, weights=w),
        gain=delta.sum() / w.sum(),
    )
    for k in ["event", "series"]:
        g = pd.factorize(d[k].to_numpy()[r])[0]
        val = np.bincount(g, delta)
        size = np.bincount(g, w)
        boot = draws(len(size))
        row[k + "_up"] = (val > 0).sum()
        row[k + "_low"], row[k + "_high"] = np.quantile((boot @ val) / (boot @ size), [0.025, 0.975])
    return row


def report(d, n, z, t, c, forecasts, roundwin, full, truth, fam):
    r = z["r"]
    first = t["y"]
    i, j = np.where(t["top"])
    w = first[i, j]
    joint = {k: np.einsum("nf,nfk->nk", full[:, :50], p) for k, p in forecasts.items()}
    answer = np.einsum("nf,nfk->nk", first, truth)
    rows = []
    pairs = [
        ("health", "constant"),
        ("weapon", "health"),
        ("range", "weapon"),
        ("signals", "range"),
        ("live", "weapon"),
        ("live", "signals"),
        ("live", "old"),
    ]
    targets = [("hp", 100), ("head", 1), ("kill", 1)]
    for scope, use in dict(all=r >= 0, core=r < n, extra=r >= n, high=full[:, 50] < 0.6).items():
        for name, ref in pairs:
            if scope != "all" and (name, ref) not in [("weapon", "health"), ("live", "weapon")]:
                continue
            keep = use[i]
            for k, (target, scale) in enumerate(targets):
                rows.append(
                    summary(
                        d,
                        r[i[keep]],
                        scope,
                        "conditional",
                        target,
                        name,
                        ref,
                        truth[i, j, k][keep] * scale,
                        forecasts[name][i, j, k][keep] * scale,
                        forecasts[ref][i, j, k][keep] * scale,
                        w[keep],
                    )
                )
                rows.append(
                    summary(
                        d,
                        r[use],
                        scope,
                        "joint",
                        target,
                        name,
                        ref,
                        answer[use, k] * scale,
                        joint[name][use, k] * scale,
                        joint[ref][use, k] * scale,
                        np.ones(use.sum()),
                    )
                )
        for name, ref in [
            ("constant", "edge"),
            ("health", "edge"),
            ("weapon", "edge"),
            ("live", "edge"),
            ("live", "weapon"),
        ]:
            rows.append(
                summary(
                    d,
                    r[use],
                    scope,
                    "win",
                    "T",
                    name,
                    ref,
                    d.win.to_numpy()[r[use]],
                    roundwin[name][use],
                    roundwin[ref][use],
                    weights(d.iloc[r[use]]),
                )
            )
    # Time-conditioned link diagnostics. Timing is not observed on held
    # forecasts, so these groups do not define an alert policy.
    for scope, mask in [("early", t["first"][i] <= 64), ("late", t["first"][i] > 64)]:
        for k, (target, scale) in enumerate(targets):
            for ref in ["weapon", "old"]:
                rows.append(
                    summary(
                        d,
                        r[i[mask]],
                        scope,
                        "conditional",
                        target,
                        "live",
                        ref,
                        truth[i, j, k][mask] * scale,
                        forecasts["live"][i, j, k][mask] * scale,
                        forecasts[ref][i, j, k][mask] * scale,
                        w[mask],
                    )
                )
    # Practical review: the first exact shooter-victim instant kill alert
    # per round. A tied first pair retains its fractional label mass.
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    for name in ["weapon", "live"]:
        prob = full[:, :50] * forecasts[name][:, :, 2]
        choice = prob.argmax(1)
        for threshold in [0.1, 0.2, 0.3, 0.5]:
            ready = np.flatnonzero(prob.max(1) >= threshold)
            if not len(ready):
                continue
            order = ready[np.lexsort((sec[ready], group[ready]))]
            keep = order[np.unique(group[order], return_index=True)[1]]
            picked = choice[keep]
            hits = t["y"][keep, picked] * c["killed"][keep, picked]
            rows.append(
                dict(
                    task="alert",
                    target="named_kill",
                    scope=str(threshold),
                    model=name,
                    n=len(keep),
                    actual=hits.mean(),
                    forecast=prob[keep, picked].mean(),
                    mass=hits.sum(),
                    lead1=hits[t["first"][keep] >= 64].sum(),
                    no_gun=(t["first"][keep] > 192).sum(),
                )
            )
    family_truth = family(c["actual"][i, j])
    groups = ["no_gun", "awp", "other_sniper", "ak", "m4", "other_rifle", "heavy_pistol", "pistol", "other"]
    for key, idx in [("held", fam[i, j]), ("observed", family_truth)]:
        for label, mask in [("all", i >= 0)] + [(name, idx == k) for k, name in enumerate(groups)]:
            if not mask.any():
                continue

            def avg(x, mask=mask):
                return np.average(x[mask], weights=w[mask])

            rows.append(
                dict(
                    task=key,
                    scope=label,
                    n=mask.sum(),
                    mass=w[mask].sum(),
                    hp=avg(c["hp"][i, j]),
                    raw=avg(c["raw"][i, j]),
                    head=avg(c["head"][i, j]),
                    kill=avg(c["killed"][i, j]),
                    same=avg(family_truth == fam[i, j]),
                    multihit=avg(c["count"][i, j] > 1),
                    over100=avg(c["raw"][i, j] > 100),
                    prior_missing=c["prior_missing"][i[mask], j[mask]].sum(),
                )
            )
    return pd.DataFrame(rows)


def main():
    if not CACHE.exists():
        build()
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    with np.load(CACHE) as a:
        c = dict(a)
    with np.load(OUT / "edgeboard-local.npz") as a:
        z = {k: a[k] for k in ["r", "state", "cue", "side", "valid"]}
    with np.load(OUT / "edgeboard-labels-local.npz") as a:
        t = dict(a)
    r = c["r"]
    np.testing.assert_array_equal(z["r"], r)
    np.testing.assert_array_equal(t["r"], r)
    np.testing.assert_array_equal(t["time"], c["time"])
    np.testing.assert_array_equal(c["hp"] > 0, t["time"] <= 192)
    assert (c["hp"] <= h[r, -1, :, 5][:, J]).all()
    assert c["prior_missing"].max() == 0
    outputs = train(d, h, n, z, t, c)
    forecasts, roundwin = outputs[:2]
    # [row, edge, (HP/100, head-hit probability, lethal probability)]
    # forecasts conditional on that first link. No realized labels here.
    np.savez_compressed(
        OUT / "costhurt-pred-local.npz",
        r=r,
        weapon=forecasts["weapon"],
        live=forecasts["live"],
        win_weapon=roundwin["weapon"],
        win_live=roundwin["live"],
    )
    rows = report(d, n, z, t, c, *outputs)
    rows.round(10).to_csv(OUT / "costhurt.csv", index=False)
    print(
        rows.query("scope=='all'")[
            ["task", "target", "model", "ref", "actual", "forecast", "mse", "gain", "event_low", "event_high"]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        build(*map(int, sys.argv[1:]))
    else:
        main()
