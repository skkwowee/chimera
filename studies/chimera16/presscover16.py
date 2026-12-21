"""Do site weights leave out an important attacker-defender matchup?

Offline spectator experiment on all preplant development snapshots.
A defender can have multiple nearby opponents, but cannot face opposite
bearings simultaneously. Estimate when a target faces overlapping threats
on divergent bearings and whether its allies could pressure the same
shooter. All positions, readiness, aim and smoke evidence end by cutoff.
Static and straight-line projected rays are geometric proxies only.

Simple adds T-minus-CT proximity at the site of highest T mass and
its product with round urgency. The site_unanswered model adds one
feature. Weight each possible shot by range, aim, HP, gear, selected
inventory and readiness proxies. Cap total pressure per shooter at one.
Discount a threat for pressure back on its source from the target and
its best supporting ally. Take the maximum adjusted threat per target,
weight by target proximity to that site and compare the two sides.
The contact subset requires any opposing sight estimate at cutoff.
It does not condition on a later shot or assert actual perception.

Gain is reference minus model Brier. Site_gain is the model loss minus
site_unanswered loss. For direct fits, give each window equal weight and
resample events. For benchmark rows, use original benchmark weights and
resample series. Intervals are conditional on fitted predictions and
exploratory across multiple comparisons. Candidate_pressure uses saved
presswin16 simple logit updates on the existing full candidate.
All common folds exclude the test event, both teams and the map. The
additional development set is included in training under these exclusions.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def advantage(v):
    """Attacking slot totals minus defending slot totals."""
    return v[:, :5].sum(1) - v[:, 5:].sum(1)


def geometry(h, r):
    x = h[r, -1]
    live = x[..., 5] > 0
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1]
    awp = inv[..., 6] > 0
    rifle = inv[..., 7:10].any(2)
    with np.load(OUT / "pastview-local.npz") as z:
        possible = z["possible"][r, -1]
        smoke = z["smoke"][r, -1]
        viewport = z["view"][r, -1]
    impairment = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1]
    sight = np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1]
    wall = sight.any(-1)
    assert not (possible & ~wall).any()
    side = np.arange(10) // 5
    valid = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    e, i, j = np.where(valid)
    edge = 5 * i + j % 5
    paths = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    np.testing.assert_array_equal(paths[r[e], edge, 0, 0, 0, 0], sight[e, i, j, 0])
    projected = np.zeros_like(wall)
    projected[e, i, j] = paths[r[e], edge, 0, :, 0, 1:].any((1, 2))
    delta = x[:, None, :, :3] - x[:, :, None, :3]
    norm = np.linalg.norm(delta, axis=3)
    unit = delta / norm[..., None].clip(1)
    near = np.exp(-norm / 850) * valid
    hp = x[..., 5] / 100
    gear = (x[..., 7] / 5000).clip(0, 1)
    quality = live * (0.25 + 0.30 * hp + 0.15 * gear + 0.15 * ready + 0.15 * (awp | rifle))
    stats = np.c_[
        advantage(ready * live), advantage(awp * live), advantage(rifle * live), advantage((item == 4) * live)
    ]
    return dict(
        x=x,
        live=live,
        near=near,
        unit=unit,
        smoke=smoke,
        wall=wall,
        viewport=viewport & valid,
        possible=possible & valid,
        projected=projected,
        ready=ready,
        awp=awp,
        rifle=rifle,
        quality=quality,
        flash=impairment,
        stats=stats,
    )


def directed(g, mode):
    """Threat assigned by each living shooter to each living rival.

    Every shooter has at most unit pressure to distribute. Visibility gets
    the largest weight. Where walls obstruct a ray, current movement alone
    may suggest a later opening. No future pose or actual damage selects
    a target. The constants are heuristic and do not measure hit chances.
    """
    x = g["x"]
    peer = rotate(g["live"])
    row = np.arange(len(x))[:, None]
    pos = x.copy()
    if mode == "rotate":
        pos[..., 3:5] = x[row, peer, 3:5]
    aim = np.exp(-degrees(pos) / 18)
    quality = g["quality"]
    if mode == "loadout":
        quality = quality[row, peer]
    if mode == "distance":
        return g["near"]
    if mode == "raw":
        return g["near"] * (0.2 + 0.8 * aim)
    opening = g["projected"]
    wall = g["wall"]
    ray = np.where(wall, 1.0, np.where(opening, 0.55, 0.15))
    if mode == "static":
        ray = np.where(wall, 1.0, 0.15)
    if mode != "dry":
        ray = ray * np.where(g["smoke"], 0.2, 1.0) * np.exp(-g["flash"][:, :, None].clip(0, 2))
    return g["near"] * (0.2 + 0.8 * aim) * ray * quality[:, :, None]


def topology(g, w, swap=False):
    """Return six pressure summaries per potential victim.

    For a threat j -> i, the ally term is the strongest k -> j with
    k distinct from i. The alternate swaps which enemy that ally covers.
    The angle test compares each rival bearing from the target to the
    strongest incoming bearing. Zero spread when only one can threaten.
    """
    row = np.arange(len(w))[:, None]
    slot = np.arange(10)[None, :]
    incoming = w.transpose(0, 2, 1)
    leader = incoming.argmax(2)
    peak = incoming.max(2)
    alternate = np.partition(incoming, -2, axis=2)[:, :, -2]
    target_to_lead = g["unit"][row, slot, leader]
    dot = (g["unit"] * target_to_lead[:, :, None]).sum(3).clip(-1, 1)
    dot[row, slot, leader] = 1
    spread = (incoming * (1 - dot) / 2).max(2)
    support = np.where(leader[:, None, :] == slot[:, :, None], alternate[:, None, :], peak[:, None, :])
    if swap:
        support = np.take_along_axis(support, rotate(g["live"])[:, None, :], axis=2)
    effective = (incoming * (1 - support) * (1 - w)).max(2)
    return np.stack([peak, alternate, spread, effective, (incoming * support).max(2), incoming.sum(2)], axis=2)


def signal(g, mass, mode="live", normalize=True):
    w = directed(g, mode)
    # The targeted site limits both the role of the shooter and the
    # importance of the target. A global control sets both weights to one.
    w = w * mass[:, :, None]
    if normalize:
        w = w / w.sum(2, keepdims=True).clip(1)
    vulnerable = topology(g, w, mode == "swap") * mass[:, :, None]
    # A positive sign denotes exposure of CTs relative to Ts.
    contrast = -advantage(vulnerable)
    return contrast


def assemble(d, h, r, dist, carrier):
    x = h[r, -1]
    live = x[..., 5] > 0
    assert live[:, :5].any(1).all() and live[:, 5:].any(1).all()
    n = len(x)
    row = np.arange(n)
    time = d.seconds.to_numpy()[r]
    late = np.exp(-np.maximum(115 - time, 0) / 30)
    route = dist[:, :, -1, :, 0]
    mass = np.exp(-route / 1200) * live[:, None, :]
    attack = mass[:, :, :5].sum(2)
    focus = attack.argmax(1)
    strength = mass[row, focus]
    away = mass[row, 1 - focus]
    power = advantage(strength)
    a, b = live.reshape(-1, 2, 5).sum(2).T
    state = np.c_[
        a,
        b,
        (a - b) / (a + b),
        a == 1,
        b == 1,
        advantage(live * x[..., 5]),
        advantage(live * x[..., 6]),
        advantage(live * x[..., 7]),
        advantage(live * (x[..., 7] >= 3500)),
        time,
        late,
    ]
    simple = np.c_[state, power, late * power]
    progress = ((dist[:, :, 0, :, 0] - route) / 440).clip(-1, 1) * live[:, None, :]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1]
    focus_mass = (mass * carrier[:, None, :]).sum(2)
    g = geometry(h, r)
    richer = np.c_[
        simple,
        g["stats"],
        carrier.any(1),
        (carrier * zone).sum(1),
        focus_mass.max(1),
        (focus_mass * attack).sum(1),
        (focus_mass * mass[:, :, 5:].sum(2)).sum(1),
        attack.max(1),
        strength[:, 5:].max(1),
        advantage(strength * progress[row, focus]),
        advantage(strength * g["quality"]),
    ]
    plain = signal(g, live, "distance")
    global_threat = signal(g, live)
    site = signal(g, strength)
    far = signal(g, away)
    base = np.c_[richer, plain[:, :3]]
    full = np.c_[base, global_threat, site]
    forms = dict(
        state=state,
        simple=simple,
        richer=richer,
        spacing=base,
        global_only=np.c_[base, global_threat],
        site_only=np.c_[base, site],
        full=full,
        other_site=np.c_[base, global_threat, far],
        no_support=np.c_[base, global_threat[:, [0, 1, 2, 5]], site[:, [0, 1, 2, 5]]],
    )
    for mode in ("rotate", "loadout", "swap", "dry", "static"):
        forms[mode] = np.c_[base, signal(g, live, mode), signal(g, strength, mode)]

    # Restrict exposure to potential simultaneous sight. The activation
    # mask already accounts for field of view, scope, smoke and flashes.
    # Contrasts use one unit of attention per attacker then sum by side.
    def compact(v, w=strength, mismatch=False):
        q = v / v.sum(2, keepdims=True).clip(1)
        s = topology(g, q, mismatch)
        net = -advantage(s)
        local = -advantage(s * w[:, :, None])
        return np.c_[net[:, 0], net[:, 3], net[:, 2], local[:, 3]]

    possible = g["possible"]
    actual = directed(g, "live") * possible
    line = g["wall"] & g["viewport"]
    vis = compact(actual)
    forms.update(
        dict(
            count=np.c_[simple, advantage(possible.sum(2))],
            available=np.c_[simple, advantage(possible.any(2)), advantage(possible.any(1))],
            plain_rays=np.c_[simple, compact(possible.astype(float))],
            peak=np.c_[simple, vis[:, 0]],
            unanswered=np.c_[simple, vis[:, 1]],
            site_unanswered=np.c_[simple, vis[:, 3]],
            no_spread=np.c_[simple, vis[:, [0, 1, 3]]],
            visual=np.c_[simple, vis],
            no_site=np.c_[simple, vis[:, :3]],
            opposite=np.c_[simple, compact(actual, away)],
            no_utility=np.c_[simple, compact(directed(g, "dry") * line)],
            wrong_ally=np.c_[simple, compact(actual, mismatch=True)],
            wrong_angle=np.c_[simple, compact(directed(g, "rotate") * possible)],
            wrong_kit=np.c_[simple, compact(directed(g, "loadout") * possible)],
            compact=np.c_[simple, compact(directed(g, "live"))],
            site_other=np.c_[simple, compact(actual, away)[:, 3]],
            site_swap=np.c_[simple, compact(actual, mismatch=True)[:, 3]],
            site_rotate=np.c_[simple, compact(directed(g, "rotate") * possible)[:, 3]],
            site_loadout=np.c_[simple, compact(directed(g, "loadout") * possible)[:, 3]],
            site_no_utility=np.c_[simple, compact(directed(g, "dry") * line)[:, 3]],
        )
    )
    # Does the same ally matter beyond the target's own return angle?
    q = actual / actual.sum(2, keepdims=True).clip(1)
    v = q.transpose(0, 2, 1)
    forms["site_no_ally"] = np.c_[simple, -advantage(strength * (v * (1 - q)).max(2))]
    forms["site_peak"] = np.c_[simple, -advantage(strength * v.max(2))]
    forms["site_count"] = np.c_[simple, -advantage(strength * possible.sum(1))]
    assert all(np.isfinite(x).all() for x in forms.values())
    return forms, dict(late=time >= 60, equal=a == b, full_roster=(a + b == 10), contact=g["possible"].any((1, 2)))


def fit(x, y, a, b):
    sc = StandardScaler()
    train = sc.fit_transform(x[a])
    model = LogisticRegression(C=0.006, solver="newton-cholesky", max_iter=60, tol=1.0e-6)
    model.fit(train, y[a])
    assert model.n_iter_.max() < 60
    return model.predict_proba(sc.transform(x[b]))[:, 1]


def common(d, n, r, forms):
    y = d.win.to_numpy(int)[r]
    seen = np.zeros(len(r), int)
    result = {key: np.full(len(r), np.nan) for key in forms}
    m = d["map"].to_numpy()[r]
    for a, b in partners(d, r, n, "both", True):
        assert not set(m[a]) & set(m[b])
        seen[b] += 1
        for name, x in forms.items():
            result[name][b] = fit(x, y, a, b)
    assert (seen == 1).all()
    assert all(np.isfinite(z).all() for z in result.values())
    return y, result


def intervals(frame):
    g = pd.factorize(frame.event)[0]
    k = g.max() + 1
    draws = np.random.default_rng(16).multinomial(k, np.ones(k) / k, size=10000)
    size = np.bincount(g)
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rd)[rd]

    def diff(v):
        score = np.bincount(g, v)
        samples = draws @ score / (draws @ size)
        lo, hi = np.quantile(samples, [0.025, 0.975])
        without = (score.sum() - score) / (len(v) - size)
        return dict(
            gain=v.mean(),
            low=lo,
            high=hi,
            positive=(score > 0).sum(),
            events=k,
            equal_event=(score / size).mean(),
            equal_round=np.average(v, weights=wt),
            worst_omission=without.min(),
        )

    return diff


def report(d, n, r, y, pred, masks):
    refs = dict(
        simple="state",
        richer="simple",
        spacing="richer",
        global_only="spacing",
        site_only="spacing",
        full="spacing",
        other_site="full",
        no_support="full",
        rotate="full",
        loadout="full",
        swap="full",
        dry="full",
        static="full",
    )
    for scope, m in dict(all=np.ones(len(r), bool), core=r < n, extra=r >= n, **masks).items():
        loss = {k: (p[m] - y[m]) ** 2 for k, p in pred.items()}
        diff = intervals(d.iloc[r[m]])
        for key, v in loss.items():
            if scope not in ("all", "core", "extra") and key not in (
                "simple",
                "full",
                "global_only",
                "no_support",
                "rotate",
                "swap",
                "visual",
                "peak",
                "count",
                "unanswered",
                "no_site",
                "wrong_ally",
                "site_unanswered",
                "site_swap",
                "site_other",
                "site_no_utility",
                "site_no_ally",
                "site_peak",
                "site_count",
            ):
                continue
            primary = refs.get(key, "simple")
            comparison = diff(v - loss["site_unanswered"])
            yield dict(
                scope=scope,
                model=key,
                reference=primary,
                n=m.sum(),
                actual=y[m].mean(),
                mean=pred[key][m].mean(),
                brier=v.mean(),
                **diff(loss[primary] - v),
                site_gain=comparison["gain"],
                site_low=comparison["low"],
                site_high=comparison["high"],
            )


def data():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r = np.flatnonzero(h[:, -1, :, 13].max(1) == 0)
    with np.load(OUT / "pressgrid-local.npz") as z:
        np.testing.assert_array_equal(z["ages"], [128, 64, 0])
        np.testing.assert_array_equal(z["live"], h[:, -1, :, 5] > 0)
        route, carrier = z["dist"][r], z["carrier"][r]
    forms, masks = assemble(d, h, r, route, carrier)
    return d, n, r, forms, masks


def benchmark(d, r, pred, masks):
    """Apply prospectively eligible corrections on the original benchmark.

    Use half the held log-odds difference against the same pressure
    control, leaving postplant and exact endpoints invariant. The correction
    fit excludes both test teams, map and event. The saved comparator
    forecasts retain their original held-team or held-map protocols.
    """
    from gaplift16 import references
    from order16 import weights
    from scipy.special import expit, logit

    dev = load_forecasts()[0]
    n = len(dev)
    y = dev.win.to_numpy()
    w = weights(dev)
    ix = r < n
    obs = r[ix]
    np.testing.assert_array_equal(y, d.win.to_numpy()[:n])
    groups = pd.factorize(dev.series)[0]
    count = groups.max() + 1
    draw = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=10000)
    for split in ("teams", "maps"):
        refs = references(split, y, w)
        with np.load(OUT / f"presswin-{split}-local.npz") as z:
            change = 0.5 * (z["simple"] - z["base"])
        src = refs["candidate"]
        updated = src.copy()
        touch = (src > 0) & (src < 1) & (change != 0)
        updated[touch] = expit(logit(src[touch]) + change[touch])
        refs["candidate_pressure"] = updated
        for ref, prior in refs.items():
            before = (prior - y) ** 2
            eligible = (prior[obs] > 0) & (prior[obs] < 1)
            for model in (
                "visual",
                "count",
                "unanswered",
                "site_unanswered",
                "site_no_utility",
                "site_other",
                "site_count",
            ):
                shift = logit(pred[model][ix].clip(1e-9, 1 - 1e-9)) - logit(pred["simple"][ix].clip(1e-9, 1 - 1e-9))
                for mode, use in (("all", eligible), ("contact", eligible & masks["contact"][ix])):
                    q = prior.copy()
                    sel = obs[use]
                    q[sel] = expit(logit(prior[sel]) + 0.5 * shift[use])
                    loss = (q - y) ** 2
                    by_series = np.bincount(groups, weights=w * (before - loss))
                    lo, hi = np.quantile(draw @ by_series, [0.025, 0.975])
                    yield dict(
                        scope="benchmark_" + split + "_" + mode,
                        reference=ref,
                        model=model,
                        n=n,
                        eligible=use.sum(),
                        actual=w @ y,
                        mean=w @ q,
                        brier=w @ loss,
                        gain=w @ (before - loss),
                        low=lo,
                        high=hi,
                        series_up=(by_series > 0).sum(),
                    )


def main():
    d, n, r, forms, masks = data()
    y, p = common(d, n, r, forms)
    out = pd.DataFrame([*report(d, n, r, y, p, masks), *benchmark(d, r, p, masks)])
    out.round(8).to_csv(OUT / "presscover.csv", index=False)
    print(
        out.query("scope=='all'")[
            ["model", "reference", "n", "brier", "gain", "low", "high", "site_gain", "site_low", "site_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
