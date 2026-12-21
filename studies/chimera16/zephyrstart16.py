"""First-clock site formation and freeze-spawn controls. Development only.

One first eligible pause per round. Check the 10-second policy separately
at every later regular clock. All comparisons are paired within policy.
Both clock-trained and review-trained forecasts are scored with equal
weight per eligible observation here. Use joint-law feasible win bounds.
Watch is the predecessor. Zero adds only the Yarn exposure and teammate
aim terms. Relay adds Yarn's one-second teammate step term to zero.
Site_near replaces the step term by defender movement toward the same
site over two seconds, gated on another defender within 1100 units of
a live opponent at any of four half-second endpoints. The fixed site
comes from the pause, never from the actual later plant. No audibility,
intent or causation is inferred from overlapping activity and movement.

Freeze-end coordinates come from replay ticks, with living players
ordered by team then account within team. Fast_spawn selects the two
shortest initial routes per team to the currently selected site.
Eco includes freeze buy totals plus current live and HP totals. Map adds
map indicators, spawn adds initial routes to both sites, formation adds
current focus, progress and movement. Fold-local ridge models predict
the Relay step increment from these raw feature groups. Only applies
this expected shift, resid keeps the remainder. Fit predicts T win,
fitplus adds the raw step shift as a covariate, fitsite adds site_near
instead. Delta blends in 30% of the direct fit change. No held score
is used in fitting. All policy choices and intervals are exploratory.
Paired series intervals treat fitted models as fixed and omit search
uncertainty. The held development panels overlap."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import OUT, development
from inventory16 import DemoParser, sources
from islegrid16 import SPLITS
from larchearly16 import LINK, WIN
from pairpaths16 import graph
from shoalgap16 import estimates
from yarnflow16 import SIDE, SIGN, steps


def freeze(frame, r):
    path = OUT / "zephyrstart-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f["xyz"]
    groups = frame.groupby(frame.series.astype(str) + "/" + frame.demo).indices
    xyz = np.full((len(frame), 10, 3), np.nan, "f")
    for path_demo, name in sources():
        if name not in groups:
            continue
        idx = groups[name]
        starts = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"][:, 0]
        t = starts[frame["round"].to_numpy()[idx] - 1]
        z = DemoParser(str(path_demo)).parse_ticks(["team_num", "health", "X", "Y", "Z"], ticks=np.unique(t).tolist())
        z = z[z.team_num.isin([2, 3]) & (z.health > 0)].sort_values(["tick", "team_num", "steamid"])
        xyz[idx] = z[["X", "Y", "Z"]].to_numpy().reshape(len(idx), 10, 3)[np.searchsorted(np.unique(t), t)]
    assert np.isfinite(xyz).all()
    np.savez(path, r=r, xyz=xyz)
    return xyz


def get():
    d, h, *_ = development()
    allr = np.load(OUT / "islegrid-local.npz")["r"]
    f = d.iloc[allr]
    first = np.flatnonzero(~f.duplicated(["series", "demo", "round"]).to_numpy())
    r = allr[first]
    frame = d.iloc[r].reset_index(drop=True)
    xyz = freeze(frame, r)
    return frame, r, first, h[r], xyz, steps(r, h, h[r, -1, :, 5] > 0)


def spawn(f, x):
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    out = np.empty((len(f), 2, 10))
    for m, ids in f.groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{m}.json")
        for site, roots in enumerate(sites(m, tree.data, info["de_" + m])):
            v, _ = routes(tree, adj, roots, x[ids])
            out[ids, site] = v[..., 0]
    return out


def side(x):
    return x.reshape(len(x), 2, 5).sum(2)


def cols(x):
    return x.reshape(len(x), -1)


def backup(x):
    eligible = (SIDE[:, None] == SIDE) & ~np.eye(10, dtype=bool)
    return np.where(eligible, x[:, None], 0).max(2)


def ridge(x, y, train, test, reg=180):
    # Train on raw known-at-clock covariates, never on cross-fit predictions.
    a = x[train].astype(float)
    b = y[train]
    mu = a.mean(0)
    sd = a.std(0).clip(1e-5)
    u = ((a - mu) / sd).clip(-4, 4)
    v = ((x[test] - mu) / sd).clip(-4, 4)
    return b.mean(0) + v @ np.linalg.solve(u.T @ u + reg * np.eye(u.shape[1]), u.T @ (b - b.mean(0)))


def controls(f, r, h, x, first, signals):
    live = h[:, -1, :, 5] > 0
    n = len(f)
    with np.load(OUT / "wakeroute-local.npz") as w:
        np.testing.assert_array_equal(w["r"][first], r)
        dist = w["dist"][first]
    with np.load(OUT / "oakgrid-local.npz") as w:
        focus = w["focus"][first]
    with np.load(OUT / "yarnflow-strict-factors-local.npz") as w:
        np.testing.assert_array_equal(w["r"][first], r)
        drive = w["drive"][first]
        adv = w["advance"][first]
        enabled = ~w["disabled"][first]

    def value(route, focus=focus):
        a = np.exp(-route / 850) * live[:, None, :]
        area = a[np.arange(n), focus]
        alt = a[np.arange(n), 1 - focus]
        return SIGN * (area + (area - backup(area)).clip(0) + 0.5 * (alt + (alt - backup(alt)).clip(0)))

    cur = value(dist[:, :, -1])
    lag = value(dist[:, :, -3])
    np.testing.assert_allclose(cur - lag, adv, atol=1e-6)
    prior = lag - value(dist[:, :, 0])
    gate = backup(signals["short"]) * (1 - drive).clip(0) * enabled[:, None]
    raw = -0.08 * adv * gate
    split = side(raw)
    parts = dict(
        short=split.sum(1),
        T=split[:, 0],
        CT=split[:, 1],
        prior=(-0.08 * prior * gate).sum(1),
        solo=(-0.08 * adv * signals["short"] * (1 - drive).clip(0) * enabled[:, None]).sum(1),
        motion=(-0.08 * adv * enabled[:, None] * (1 - drive).clip(0)).sum(1),
        fast=(-0.08 * adv * backup(signals["fast_close"]) * (1 - drive).clip(0) * enabled[:, None]).sum(1),
    )
    ct = SIDE == 1
    cross = backup(signals["fast_close"])
    near = backup(signals["near"])
    factors = -0.08 * (1 - drive).clip(0) * enabled[:, None] * ct
    wrong = value(dist[:, :, -1], 1 - focus) - value(dist[:, :, -3], 1 - focus)
    at = np.exp(-dist[np.arange(n), focus, -1] / 850)
    alt = np.exp(-dist[np.arange(n), 1 - focus, -1] / 850)
    delta_focus = at - np.exp(-dist[np.arange(n), focus, -3] / 850)
    delta_alt = alt - np.exp(-dist[np.arange(n), 1 - focus, -3] / 850)
    push = adv > 0
    parts.update(
        CT_near=(factors * adv * near).sum(1),
        CT_fast=(factors * adv * cross).sum(1),
        CT_focus=(factors * delta_focus * cross).sum(1),
        CT_alt=(factors * delta_alt * cross).sum(1),
        CT_wrong=(factors * wrong * cross).sum(1),
        CT_any=(factors * adv).sum(1),
        CT_gain=(factors * adv * cross * push).sum(1),
        CT_loss=(factors * adv * cross * ~push).sum(1),
        CT_lag=(factors * prior * cross).sum(1),
        CT_reverse=(factors * (-adv) * cross).sum(1),
        CT_both=(factors * (adv + prior) * cross).sum(1),
        CT_partner=(factors * (adv + prior) * backup(signals["short"])).sum(1),
        CT_actor=(factors * (adv + prior) * signals["fast_close"]).sum(1),
        CT_distant=(factors * (adv + prior) * (1 - cross)).sum(1),
        CT_sprint=(factors * (adv + prior) * backup(signals["fast"])).sum(1),
        CT_rival=(factors * (adv + prior) * signals["fast_close"][:, :5].any(1)[:, None]).sum(1),
        CT_both_wrong=(factors * (value(dist[:, :, -1], 1 - focus) - value(dist[:, :, 0], 1 - focus)) * cross).sum(1),
    )

    # Pure site progress. Keep holder focus and currently living players
    # fixed at the pause, dropping the other-site half weight and depth bonus.
    def access(lag, which):
        return np.exp(-dist[np.arange(n), which, lag] / 850) * live

    area = access(-1, focus)
    old = access(0, focus)
    depth = (area - backup(area)).clip(0) - (old - backup(old)).clip(0)
    advance = area - old
    alt = access(-1, 1 - focus) - access(0, 1 - focus)
    change = access(-3, focus) - old
    for tag, activity in dict(
        near=near,
        fast=cross,
        step=backup(signals["short"]),
        rival=signals["near"][:, :5].any(1)[:, None],
        self=signals["near"],
        none=1,
        far=1 - near,
    ).items():
        parts["site_" + tag] = (factors * advance * activity).sum(1)
    for tag, delta in dict(
        away=alt,
        prior=change,
        recent=advance - change,
        depth=advance + depth,
        retreat=advance.clip(max=0),
        close=advance.clip(min=0),
        other=adv + prior,
    ).items():
        parts["site_" + tag] = (factors * near * delta).sum(1)
    parts["site_double"] = 2 * parts["site_near"]
    parts["site_half"] = 0.5 * parts["site_near"]
    parts["site_T"] = 0.08 * (advance * near * (1 - ct) * (1 - drive).clip(0) * enabled[:, None]).sum(1)
    parts.update(approach(h, live, dist, focus, drive, enabled))
    np.testing.assert_allclose(parts["site_near"], parts["gate_near"], atol=1e-7)
    parts["CT_mix"] = 0.5 * (parts["CT_both"] + parts["CT_partner"])
    parts["CT_mix2"] = 2 * parts["CT_mix"]
    # Split the current movement credit by the mover's spawn route rank to
    # the current site. Rotating spawn assignment leaves all activity intact.
    dist0 = spawn(f, x)
    route = dist0[np.arange(n), focus].reshape(n, 2, 5)
    order = route.argsort(2, kind="stable").argsort(2, kind="stable")
    front = order < 2
    parts["fast_spawn"] = (raw * cols(front)).sum(1)
    parts["slow_spawn"] = (raw * cols(~front)).sum(1)
    parts["wrong_spawn"] = (raw * cols(np.roll(front, 2, axis=2))).sum(1)
    buy = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0]
    equip = side(buy[:, :, 2])
    hp = side(h[:, -1, :, 5])
    alive = side(live)
    diff = equip[:, 0] - equip[:, 1]
    full = (hp == 500).all(1)
    balanced = abs(diff) <= 3000
    group = dict(
        first=np.ones(n, bool),
        clean=full,
        clean_equal=full & balanced,
        uneven=~balanced,
        T_rich=diff > 3000,
        CT_rich=diff < -3000,
        wounded=~full,
        no_threat=(drive.max(1) == 0) & full,
        first10=f.seconds.to_numpy() == 10,
        T_credit=parts["short"] > 1e-6,
        CT_credit=parts["short"] < -1e-6,
        any_step=signals["short"].any(1),
        no_step=~signals["short"].any(1),
    )
    pos = h[:, -1, :, :3]
    speed = np.linalg.norm(pos - h[:, -3, :, :3], axis=2)
    gap = np.linalg.norm(pos[:, None] - pos[:, :, None], axis=-1)
    nearest = np.where((SIDE[:, None] != SIDE) & live[:, None], gap, 9999).min(2)

    def stats(a):
        b = a.reshape(n, -1, 5)
        return np.c_[b.mean(2), b.std(2), b.min(2), b.max(2)]

    eco = np.c_[
        equip,
        side(buy[:, :, 1]),
        side(buy[:, :, 3]),
        side(buy[:, :, 4]),
        side(buy[:, :, 5]),
        np.tanh(diff / 5500),
        abs(diff),
        hp,
        alive,
    ]
    base = np.c_[eco, pd.get_dummies(f["map"], dtype=float).values]
    spawn_cov = np.c_[base, stats(dist0), stats(dist0[:, 0] - dist0[:, 1])]
    formation = np.c_[
        spawn_cov,
        focus,
        stats(dist),
        stats(speed),
        stats(nearest),
        side(adv),
        side(prior),
        side(cur),
        side(drive),
        side((nearest <= 1100) & live),
        side((nearest <= 1100) & live & (speed >= 170)),
    ]
    assert np.max(np.linalg.norm(x[f.seconds == 10] - h[f.seconds == 10, 0, :, :3], axis=-1)) < 650
    for name, mask in dict(open=f["round"].to_numpy() == 1, gear_full=(equip.min(1) >= 20000)).items():
        group[name] = mask
    for name in sorted(f["map"].unique()):
        group["omit_" + name] = f["map"].to_numpy() != name
    return parts, group, dict(eco=eco, map=base, spawn=spawn_cov, formation=formation), split


def approach(h, live, dist, focus, drive, enabled):
    """Unclipped T forecast shift replacing Relay step term."""
    n = len(h)

    def contacts(lags):
        pos = h[:, lags, :, :3]
        dis = np.linalg.norm(pos[:, :, None] - pos[:, :, :, None], axis=-1)
        ok = (SIDE[:, None] != SIDE) & live[:, None] & live[:, :, None]
        return ((dis <= 1100) & ok[:, None]).any((1, 3))

    near = contacts(slice(-4, None))
    lag = contacts(slice(-8, -4))
    recent = contacts(slice(-2, None))
    early = contacts(slice(-4, -2))
    area = np.exp(-dist[np.arange(n), focus] / 850) * live[:, None]
    alt = np.exp(-dist[np.arange(n), 1 - focus, -1] / 850) * live
    advance = area[:, -1] - area[:, 0]
    raw = -0.08 * advance * (1 - drive).clip(0) * enabled[:, None] * (SIDE == 1)
    closest = area[:, -1] >= alt
    wrong = backup(near).reshape(n, 2, 5)
    # Rotate only among living teammates, leave inactive opportunities masked.
    from gapfresh16 import rotate

    partner = rotate(live)
    rotated = cols(wrong)[np.arange(n)[:, None], partner]
    terms = {}
    for tag, event in dict(
        near=near,
        recent=recent,
        early=early,
        prior=lag,
        new=near & ~lag,
        old=near & lag,
        forward=near & (advance > 0),
        away=near & (advance <= 0),
        focused=near & closest,
        opposite=near & ~closest,
    ).items():
        terms["gate_" + tag] = (raw * backup(event)).sum(1)
    terms["gate_wrong"] = (raw * rotated).sum(1)
    terms["gate_flat"] = (raw * near[:, 5:].any(1)[:, None]).sum(1)
    return terms


def later(rows, first, part):
    """Replay same simple rule at later preplant pauses as a timing control."""
    d, h = development()[:2]
    with np.load(OUT / "yarnflow-strict-factors-local.npz") as a:
        r = a["r"]
        drive = a["drive"]
        enabled = ~a["disabled"]
        focus = a["focus"]
    with np.load(OUT / "wakeroute-local.npz") as w:
        np.testing.assert_array_equal(w["r"], r)
        dist = w["dist"]
    live = h[r, -1, :, 5] > 0
    raw = approach(h[r], live, dist, focus, drive, enabled)["gate_near"]
    np.testing.assert_allclose(raw[first], part["site_near"], atol=1e-7)
    np.savez(OUT / "zephyrstart-adjust-local.npz", r=r, first=first, delta=raw)
    f = d.iloc[r].reset_index(drop=True)
    y = f.win.to_numpy()
    clock = f.seconds.to_numpy()
    bands = dict(
        sec10=clock == 10,
        sec15=clock == 15,
        sec20=clock == 20,
        sec25_40=(clock >= 25) & (clock <= 40),
        late=clock > 40,
        preplant=clock >= 0,
    )
    for policy in ("clock", "review"):
        with np.load(OUT / f"yarnflow-strict-{policy}-local.npz") as a:
            np.testing.assert_array_equal(r, a["r"])
            short = a["relay_short"] @ WIN
            base = a["relay_none"] @ WIN
            flow = a["relay_none"] @ LINK
        with np.load(OUT / f"umberjoint-strict-{policy}-local.npz") as w:
            np.testing.assert_array_equal(w["r"], r)
            prior = w["blend"] @ WIN
        with np.load(OUT / "yarnflow-strict-factors-local.npz") as a:
            unclipped = prior + (a["watch"] + a["lone"] + a["team"]).sum(1) * enabled

        def clip(p, flow=flow):
            return p.clip(flow[:, 3], 1 - flow[:, 2])

        np.testing.assert_allclose(base, clip(unclipped), atol=2e-6)
        for name, mask in bands.items():
            for tag, shift in dict(site_near=raw, site_double=raw * 2, early_only=raw, early_double=2 * raw).items():
                p = clip(unclipped + shift)
                if tag.startswith("early_"):
                    if name != "preplant":
                        continue
                    p = np.where(clock == 10, p, short)
                el = (short[mask] - y[mask]) ** 2
                loss = (p[mask] - y[mask]) ** 2
                bounds, n, up = estimates(f[mask], (el - loss)[:, None])
                rows.append(
                    dict(
                        split="strict",
                        policy=policy,
                        scope=name,
                        ref="relay",
                        model=tag,
                        n=mask.sum(),
                        T_win=y[mask].mean(),
                        prior=short[mask].mean(),
                        prob=p[mask].mean(),
                        shift=abs(p[mask] - short[mask]).mean(),
                        base=el.mean(),
                        score=loss.mean(),
                        gain=(el - loss).mean(),
                        low=bounds[0, 0],
                        high=bounds[1, 0],
                        series=n,
                        up=up[0],
                    )
                )


def evaluate(s, frame, r, first, split, part, group, design, rows):
    with np.load(OUT / "islegrid-local.npz") as a:
        r_full = a["r"]
        test = a[s + "_test"]
        train = a[s + "_train"][:, first]
    incl = test.any(0)
    use = incl[first]
    ix = np.searchsorted(np.flatnonzero(incl), first[use])
    test = test[:, first]
    assert (test.sum(0) == use).all() and not (train & test).any()
    f = frame[use].reset_index(drop=True)
    y = frame.win.to_numpy().astype(float)
    pred = {}
    for label, target in design.items():
        o = np.full_like(split, np.nan)
        raw = np.full(len(y), np.nan)
        add = raw.copy()
        site = raw.copy()
        for a, b in zip(train, test):
            if not b.any():
                continue
            o[b] = ridge(target, split, a, b)
            # Raw controls plus a signed opportunity index. No held model score in fit.
            raw[b] = ridge(target, y, a, b)
            add[b] = ridge(np.c_[target, split.sum(1)], y, a, b)
            site[b] = ridge(np.c_[target, part["site_near"]], y, a, b)
        pred[label] = (
            o[use].sum(1),
            raw[use].clip(0.025, 0.975),
            add[use].clip(0.025, 0.975),
            site[use].clip(0.025, 0.975),
        )
    y = y[use]

    def read(stem, k):
        with np.load(OUT / (stem + "-local.npz")) as a:
            np.testing.assert_array_equal(r_full[incl], a["r"])
            return a[k][ix]

    for policy in ["clock", "review"]:
        stem = f"yarnflow-{s}-{policy}"
        ref = read(f"wakeflow-{s}-{policy}", "watch")
        watch = ref @ WIN
        flow = ref @ LINK
        short = read(stem, "relay_short") @ WIN
        zero = read(stem, "relay_none") @ WIN
        with np.load(OUT / f"yarnflow-{s}-factors-local.npz") as a:
            np.testing.assert_array_equal(r[use], a["r"][ix])
            add = (a["lone"][ix] + a["team"][ix]).sum(1) * (~a["disabled"][ix])

        def clip(p, flow=flow):
            return p.clip(flow[:, 3], 1 - flow[:, 2])

        np.testing.assert_allclose(clip(watch + add), zero, atol=2e-6)
        base = watch + add
        q = part["short"][use]
        np.testing.assert_allclose(clip(base + q), short, atol=2e-6)
        p = dict(
            watch=watch,
            zero=zero,
            relay=short,
            double=clip(base + 2 * q),
            triple=clip(base + 3 * q),
            reverse=clip(base - q),
        )
        p.update({k: clip(base + t[use]) for k, t in part.items() if k != "short"})
        contrast = [("watch", "relay"), ("watch", "zero"), ("zero", "relay"), ("relay", "double"), ("relay", "triple")]
        for k, (expected, raw, add, site) in pred.items():
            p[k + "_only"] = clip(base + expected)
            p[k + "_resid"] = clip(base + q - expected)
            p[k + "_fit"] = raw
            p[k + "_fitplus"] = add
            p[k + "_fitsite"] = site
            contrast.extend([(k + "_fit", k + "_fitsite"), (k + "_fitplus", k + "_fitsite")])
            p[k + "_delta"] = clip(short + 0.3 * (add - raw))
            contrast.extend(
                [("zero", k + "_only"), ("zero", k + "_resid"), (k + "_fit", k + "_fitplus"), ("relay", k + "_delta")]
            )
        contrast.extend(
            [
                ("zero", k)
                for k in [
                    "T",
                    "CT",
                    "fast_spawn",
                    "slow_spawn",
                    "wrong_spawn",
                    "fast",
                    "motion",
                    "solo",
                    "prior",
                    "reverse",
                ]
            ]
        )
        contrast.extend([("zero", k) for k in part if k.startswith(("CT_", "site_"))])
        contrast.extend([("relay", k) for k in part if k.startswith("site_")])
        contrast.extend(
            [
                (k, "site_near")
                for k in ["site_away", "site_prior", "site_self", "site_fast", "site_step", "site_none", "CT_both"]
            ]
        )
        contrast.extend([("relay", k) for k in ("CT_mix", "CT_mix2", "CT_both", "CT_partner")])
        contrast.extend([(k, "CT_both") for k in ("CT_both_wrong", "CT_actor", "CT_distant", "CT_sprint", "CT_rival")])
        contrast.extend([(k, "relay") for k in ["fast", "motion", "solo", "prior"]])
        contrast.extend([(k, "site_near") for k in part if k.startswith("gate_") and k != "gate_near"])
        err = {k: (v - y) ** 2 for k, v in p.items()}
        for name, m in group.items():
            mask = m[use]
            if mask.sum() < 20:
                continue
            pairs = (
                contrast
                if name == "first"
                else contrast[:3] + [("relay", "CT_mix"), ("relay", "CT_both"), ("relay", "site_near")]
            )
            if policy == "review" and name != "first":
                continue
            if s != "strict" and name not in ("first", "clean_equal"):
                continue
            diffs = np.stack([err[a] - err[b] for a, b in pairs], 1)[mask]
            bounds, n, up = estimates(f[mask], diffs)
            for j, (a, b) in enumerate(pairs):
                rows.append(
                    dict(
                        split=s,
                        policy=policy,
                        scope=name,
                        ref=a,
                        model=b,
                        n=mask.sum(),
                        T_win=y[mask].mean(),
                        prior=p[a][mask].mean(),
                        prob=p[b][mask].mean(),
                        shift=np.mean(abs((p[b] - p[a])[mask])),
                        base=err[a][mask].mean(),
                        score=err[b][mask].mean(),
                        gain=diffs[:, j].mean(),
                        low=bounds[0, j],
                        high=bounds[1, j],
                        series=n,
                        up=up[j],
                    )
                )


def main():
    f, r, ix, h, x, sound = get()
    assert np.array_equal(np.sort(f.seconds.unique()), [10, 15, 20, 40])
    part, group, design, split = controls(f, r, h, x, ix, sound)
    rows = []
    for s in SPLITS:
        evaluate(s, f, r, ix, split, part, group, design, rows)
    later(rows, ix, part)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "zephyrstart.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
