"""Conditional round value of the second opposing firearm kill by +5s.

At preplant snapshots compare held round value at matched T/CT casualty
counts. Diagnostic rows may use the realized count, identities and kill
positions. Prospective rows never use a future player, location or count.
The fight site is defined from the cutoff's attackers and C4 pressure.
Spatial proxies are spectator measures and cannot identify intent.
The forecast is the held braidrate pressure law with the same all-cause
casualty pricing. Only orders with exactly two gun kills and no other
casualty can change. Keep their mass fixed. Apply a ridge logistic update
to the held payoff for the two named victims, then marginalize over all
candidate orders, retaining the baseline on individual masses <=1e-7.
Fit corrections within each training fold on two-gun examples, including
when additional losses occur. The offset uses training-only fit values
for training and reproduces held identity prices for scoring.

All and busy (predicted branch probability at least .2) are prospective
with equal weight per series and per round within series. Other scopes
use actual events and equal
clocks. Two_guns includes subsequent losses, only_two excludes any
additional casualty. Equal restricts to exactly one loss per side. Event
substitutes actual kill coordinates into the location features. The
focus site, carrier and C4 reference location always remain at cutoff.
Other substitutes the opposite site. Wrong rotates added location and
C4 features within living teams. Contrast reports first-minus-second
group rates for the first shooter's team except for location and carrier
comparisons which use T wins. Quick means at most 64 ticks between kills.
Series intervals resample entire series at fixed predictions. All results
are exploratory on development only.

Build positions with --extract 0 to 3 separately. Then --prepare followed
by --split per development split and --score, or omit flags to run all.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import SECOND, read, sequences


def file(tag):
    return OUT / f"tidetail-{tag}-local.npz"


def extract(shard):
    """Diagnostic locations only. Restrict to the 83 development demos."""
    from fireclock16 import DemoParser, sources

    d = development()[0]
    grouped = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    keys = set(sorted(grouped)[shard::4])
    seen = set()
    data = []
    for path, name in sources():
        if name not in keys or name in seen:
            continue
        seen.add(name)
        key = name.replace("/", "_")
        ticks = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        parser = DemoParser(str(path))
        e = dict(parser.parse_events(["player_death"], player=["X", "Y", "Z"]))["player_death"]
        pose = parser.parse_ticks(["health", "team_num"], ticks=ticks[:, 0].tolist())
        live = pose[(pose.health > 0) & pose.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        group = d.iloc[grouped[name]]
        for number, frame in group.groupby("round"):
            t, end = ticks[number - 1]
            s = live.loc[t]
            names = pd.Index(list(map(str, sorted(s.index[s.team_num == 2]) + sorted(s.index[s.team_num == 3]))))
            assert len(names) == 10
            use = e[(e.tick >= t) & (e.tick <= end)]
            i = names.get_indexer(use.attacker_steamid.astype(str))
            j = names.get_indexer(use.user_steamid.astype(str))
            xyz = use[["user_X", "user_Y", "user_Z", "attacker_X", "attacker_Y", "attacker_Z"]].to_numpy()
            data.append(np.c_[np.full(len(use), frame.index.min()), use.tick.to_numpy() - t, i, j, xyz])
        print("shard", shard, len(seen), flush=True)
    assert seen == keys
    np.savez(file("positions-" + str(shard)), keys=np.asarray(sorted(keys)), events=np.vstack(data))


def event_positions(d, data, rows, k, l):
    """Death and shooter coordinates are diagnostic, never forecast inputs."""
    from gapradar16 import sites
    from gapsitegrid16 import routes
    from pairpaths16 import graph

    keys = []
    bank = []
    for shard in range(4):
        with np.load(file("positions-" + str(shard))) as f:
            keys.extend(f["keys"].tolist())
            bank.append(f["events"])
    assert len(keys) == 83 and set(keys) == set(d.series.astype(str) + "/" + d.demo)
    events = np.vstack(bank)
    wanted = events[:, 2] // 5 != events[:, 3] // 5
    events = events[wanted & (events[:, 2] >= 0) & (events[:, 3] >= 0)]
    key = pd.MultiIndex.from_arrays(events[:, :4].astype(int).T)
    assert key.is_unique
    r = data["r"][rows]
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    early = pd.Series(np.arange(len(d))).groupby(group).transform("min").to_numpy()[r]
    clock = d.seconds.to_numpy()[r].astype(int) * 64
    out = []
    for slot, field in [(k, "lead"), (l, "time")]:
        target = pd.MultiIndex.from_arrays([early, clock + data[field][rows], I[slot], J[slot]])
        matched = key.get_indexer(target)
        assert (matched >= 0).all(), (matched < 0).sum()
        out.extend([events[matched, 7:10], events[matched, 4:7]])
    xyz = np.stack(out, 1)
    assert np.isfinite(xyz).all() and not (xyz == 0).all(2).any()
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    route = np.zeros((len(xyz), 2, 4))
    ok = np.zeros_like(route, dtype=bool)
    for name, q in d.iloc[r].reset_index(drop=True).groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        for s, roots in enumerate(sites(name, tree.data, info["de_" + name])):
            distance, ok[q, s] = routes(tree, adj, roots, xyz[q])
            route[q, s] = distance[..., 0]
    print("matched", len(xyz), "snap fallback", int((~ok).sum()), flush=True)
    return xyz, route, ok


def prep():
    import cresttail16
    from commitjoint16 import data
    from leanforce16 import models
    from shoretail16 import labels
    from strandcount16 import branch_fields
    from strandgrid16 import grid, targets
    from strandvalue16 import actors

    d, h = development()[:2]
    t = read()
    r = t["r"]
    i, w, k, l = sequences(t)
    eligible = l >= 0
    i, w, k, l = [v[eligible] for v in (i, w, k, l)]
    a, b = I[k] // 5, I[l] // 5
    role = np.select([I[k] == J[l], I[k] == I[l], a != b], [0, 1, 2], default=3)
    order = labels(cresttail16.outcomes())[2]
    np.testing.assert_array_equal(role, order[order != 4])
    xyz, dist, valid = event_positions(d, t, i, k, l)
    g, objective = data()
    np.testing.assert_array_equal(g["r"], r)
    event = dist[np.arange(len(i)), objective["site"][i]]
    here = h[r, -1, :, :3].astype(float)
    slots = np.stack([I[k], J[k], I[l], J[l]], 1)
    travel = np.linalg.norm(xyz - here[i[:, None], slots], axis=2)
    print("travel", np.quantile(travel, [0, 0.5, 0.95, 0.99, 1]), flush=True)
    live = g["live"]
    carrier = g["carrier"]
    count = live.reshape(-1, 2, 5).sum(2)
    dead = targets()[r] > 0
    assert dead[i, J[k]].all() and dead[i, J[l]].all()
    loss = dead.reshape(-1, 2, 5).sum(2)
    cell = 6 * loss[:, 0] + loss[:, 1]
    mark = loss[i].sum(1) == 2
    np.testing.assert_array_equal(cell[i][mark], (2 + 5 * (a + b))[mark])
    pre, state, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    context = np.c_[state[r], book["count"][r], book["skilled"][r, 0]]
    names = np.einsum("njk,nj->nk", actors(grid())[r], dead)
    design = np.c_[context, branch_fields(count, loss[:, 0], loss[:, 1]), names]
    c4 = (here * carrier[:, :, None]).sum(1)

    def near(v, id_):
        return np.exp(-np.linalg.norm(v - c4[id_, None, :], axis=2) / 900) * carrier[id_].any(1)[:, None]

    q = np.arange(len(r))
    danger = near(here, q)
    event_bomb = near(xyz, i)
    distance = np.linalg.norm(here[:, :, None] - here[:, None, :], axis=3)
    spacing = np.linalg.norm(xyz[:, 1] - xyz[:, 3], axis=1)
    geom = np.stack([g["route"][:, 0], g["route"][:, 1], danger, carrier], axis=2)
    time = g["clock"]
    print("count", len(r), len(i), w.sum(), w @ mark, flush=True)
    np.savez(
        file("base"),
        r=r,
        i=i,
        k=k,
        l=l,
        w=w,
        role=role,
        exact=mark,
        clock=time,
        cell=cell,
        y=d.win.to_numpy()[r],
        design=design,
        site=event,
        slot=slots,
        event_bomb=event_bomb,
        valid=valid,
        travel=travel,
        separation=spacing,
        geom=geom,
        distance=distance,
        peer=g["peer"],
        untied=~(t["last"] | t["alt"])[i],
    )


def correction(x, y, offset, w):
    """Ridge logistic update to the training-fold victim price."""
    from scipy.special import expit

    theta = np.zeros(x.shape[1])
    penalty = 25
    for _ in range(40):
        p = expit(offset + x @ theta)
        grad = x.T @ (w * (p - y)) + penalty * theta
        curvature = w * p * (1 - p)
        matrix = x.T @ (x * curvature[:, None]) + penalty * np.eye(len(theta))
        step = np.linalg.solve(matrix, grad)
        theta -= step
        if np.max(np.abs(grad)) < 1e-7:
            break
    else:
        raise RuntimeError("offset did not converge")
    return theta


def rows(z, i, k, l, actual=False):
    """Four actors in the order killer, victim, killer, victim.

    Slot indices can repeat only for a trade or a repeated shooter.
    Candidate features use cutoff actors in those roles. The actual
    substitute is a separate retrospective test.
    """
    a = np.where(I[k] < 5, 1.0, -1.0)
    b = np.where(I[l] < 5, 1.0, -1.0)
    trade = I[k] == J[l]
    repeat = I[k] == I[l]
    swap = a != b
    late = np.exp((z["clock"][i] - 115).clip(max=0) / 35.0)
    base = np.c_[a + b, swap, ~swap]
    role = np.c_[a * swap, a * trade, a * repeat, trade, repeat]
    slot = np.stack([I[k], J[k], I[l], J[l]], 1)
    src = i[:, None]

    def details(place, target=0, truth=False):
        pos = z["geom"][src, place]
        site = pos[:, :, target]
        bomb = pos[:, :, 2]
        c4 = pos[:, :, 3]
        distance = z["distance"][i, place[:, 1], place[:, 3]]
        if truth:
            site = z["site"]
            bomb = z["event_bomb"]
            distance = z["separation"]
        close = np.exp(-distance / 950)
        k0, v0, k1, v1 = np.exp(-site.T / 900)
        lost = a * v0 + b * v1
        taken = a * k0 + b * k1
        occupy = b * k1
        site_features = np.c_[
            lost, taken, occupy, (lost + taken) * late, b * close, close, (v0 + v1), b * k1 * trade, a * k0 * repeat
        ]
        u, v, x, y = bomb.T
        nearby = a * v + b * y
        held = c4[:, 1] + c4[:, 3]
        cover = np.c_[
            nearby,
            a * u + b * x,
            b * x,
            nearby * late,
            held * late,
            held * (v0 + v1),
            held * close,
            c4[:, 2],
            c4[:, 0],
            trade * (a * v + b * y),
        ]
        return site_features, cover

    site, cover = details(slot)
    alt = details(slot, 1)[0]
    wrong, mixed = details(z["peer"][src, slot])
    values = [base, role, site, cover, alt, wrong, mixed]
    if actual:
        values.extend(details(slot, truth=True))
    dim = np.cumsum([0] + [v.shape[1] for v in values])
    sizes = [list(range(u, v)) for u, v in itertools.pairwise(dim)]
    keys = dict(
        sides=[0],
        role=[0, 1],
        site=[0, 1, 2],
        full=[0, 1, 2, 3],
        other=[0, 1, 4, 3],
        wrong=[0, 1, 5, 6],
        no_role=[0, 2, 3],
    )
    if actual:
        keys.update(event=[0, 1, 7, 8], event_site=[0, 1, 7])
    return np.concatenate(values, axis=1), {k: np.concatenate([sizes[j] for j in cols]) for k, cols in keys.items()}


def load(split, r):
    from braidtail16 import read as read_tail

    def held(name, key):
        with np.load(OUT / f"{name}-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            return f[key]

    rate = held("reticledir", "support")
    q = held("triggerjoint", "pooled")
    ratio = rate[:, :50] / q[:, :50].clip(1e-90)
    joint = held("replymix", "two")
    corrected = held("breachgrid", "pressure")
    # Match breachgrid normalization to machine precision.
    norm = (ratio * (held("replymix", "single") + joint.sum(2, dtype=float))).sum(1) + rate[:, 50]
    ratio /= norm[:, None]
    u = read_tail(split)
    np.testing.assert_array_equal(r, u["r"])
    return dict(ratio=ratio, two=joint, corrected=corrected, tail=u, win=held("braidrate", "pressure_win"))


def integrate(z, member, loc, p, coefs, held):
    from breachgrid16 import PROJ
    from scipy.special import expit

    last = p["tail"]
    # Number of Ts killed among the two opposing firearm deaths.
    deaths = I[:, None] // 5 + I[SECOND] // 5
    cell = 2 + 5 * deaths
    # STRATA [0,2],[1,1],[2,0] => 5,4,3.
    group = 5 - deaths
    methods = list(coefs)
    betas = np.stack([coefs[name] for name in methods], 1)
    for start in range(0, len(member), 192):
        clock = member[start : start + 192]
        q = loc[clock]
        mass = p["two"][q] * p["ratio"][q, :, None]
        fold = mass.reshape(len(q), -1) @ PROJ
        np.testing.assert_allclose(fold[:, 11:], p["corrected"][q, 11:], atol=1e-8)
        mass *= last["residual"][q[:, None, None], group, cell]
        held["weight"][q] = mass.sum((1, 2))
        # Leave a vanishing tail of individual orders at the identity
        # value. Record its mass as a worst-case error bound.
        ix, k, where = np.where(mass > 1e-7)
        l = SECOND[k, where]
        w = mass[ix, k, where]
        here = q[ix]
        held["tail"][q] = mass.sum((1, 2)) - np.bincount(ix, weights=w, minlength=len(q))
        baseline = last["base"][here, cell[k, where]] + last["price"][here, J[k]] + last["price"][here, J[l]]
        price = expit(baseline)
        X, _ = rows(z, clock[ix], k, l)
        impact = expit(baseline[:, None] + X @ betas) - price[:, None]
        for j, name in enumerate(methods):
            held[name][q] += np.bincount(ix, weights=w * impact[:, j], minlength=len(q))


def fit(split):
    from commitjoint16 import fitlog
    from scipy.special import expit

    with np.load(file("base")) as f:
        z = dict(f)
    d = development()[0]
    r = z["r"]
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    p = load(split, r[use])
    names = p["tail"]
    n = use.sum()
    idx = z["i"]
    loc = np.cumsum(use) - 1
    frame = z["design"]
    features, cols = rows(z, idx, z["k"], z["l"], True)
    actual = z["exact"]
    # Diagnostic and prospective designs share only the cutoff
    # coordinates, ending at the peer control.
    width = cols["wrong"].max() + 1
    np.testing.assert_array_equal(rows(z, idx, z["k"], z["l"])[0], features[:, :width])
    y = z["y"]
    diag = {k: np.zeros(len(idx)) for k in ["count", "identity", *cols]}
    out = {k: p["win"].copy() for k in ["identity"] + list(cols) if not k.startswith("event")}
    out.update(weight=np.zeros(n), tail=np.zeros(n))
    seen = np.zeros(len(use), bool)
    for step, (a, b) in enumerate(groups):
        assert not (a & b).any() and not seen[b].any()
        seen[b] = True
        obs = a[idx]
        j = b[idx]
        id_fit = fitlog(frame[a], y[a])
        base = frame @ id_fit.coef_[0] + id_fit.intercept_[0]
        # Check independently reconstructed base against braidtail on
        # every actual two-death order of the held fold.
        h = j & actual
        row = loc[idx[h]]
        reference = (
            names["base"][row, z["cell"][idx[h]]]
            + names["price"][row, J[z["k"][h]]]
            + names["price"][row, J[z["l"][h]]]
        )
        np.testing.assert_allclose(reference, base[idx[h]], atol=1e-8)
        count = fitlog(frame[a, :-8], y[a])
        diag["count"][j] = count.predict_proba(frame[idx[j], :-8])[:, 1]
        diag["identity"][j] = expit(base[idx[j]])
        fits = {}
        for name, col in cols.items():
            params = correction(features[obs][:, col], y[idx[obs]], base[idx[obs]], z["w"][obs])
            diag[name][j] = expit(base[idx[j]] + features[j][:, col] @ params)
            if name in out:
                fits[name] = np.zeros(width)
                fits[name][col] = params
        integrate(z, np.flatnonzero(b), loc, p, fits, out)
        if step % 15 == 0:
            print(split, step, len(groups), flush=True)
    np.testing.assert_array_equal(seen, use)
    for name, v in out.items():
        assert v.min() > -1e-8 and v.max() < 1 + 1e-8, name
    print(split, "tail max", out["tail"].max(), "mean", out["tail"].mean(), flush=True)
    np.savez(file(split), r=r[use], **out, **{"diag_" + k: v[use[idx]] for k, v in diag.items()})


def intervals(frame, w, difference):
    code = pd.factorize(frame.series)[0]
    n = code.max() + 1
    cnt = np.bincount(code, w)
    eff = np.stack([np.bincount(code, w * v) for v in difference.T], 1)
    draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=10000)
    den = draws @ cnt
    low, high = np.quantile((draws[den > 0] @ eff) / den[den > 0, None], [0.025, 0.975], axis=0)
    leave = (eff.sum(0) - eff) / (cnt.sum() - cnt[:, None])
    return dict(
        series_n=np.full(len(low), n),
        series_up=(eff > 0).sum(0),
        series_low=low,
        series_high=high,
        series_omit_min=leave.min(0),
        series_omit_max=leave.max(0),
    )


def compare(split, scope, frame, w, bank):
    y = frame.win.to_numpy()
    pairs = [("identity", v) for v in bank if v != "identity"] + [
        ("sides", "role"),
        ("role", "full"),
        ("role", "site"),
        ("wrong", "full"),
        ("site", "full"),
        ("no_role", "full"),
        ("other", "full"),
    ]
    if "count" in bank:
        pairs.extend(
            [
                ("count", "identity"),
                ("count", "event"),
                ("role", "event"),
                ("role", "event_site"),
                ("full", "event"),
                ("event_site", "event"),
            ]
        )
    p = np.column_stack([bank[a] for a, b in pairs])
    q = np.column_stack([bank[b] for a, b in pairs])
    ref = (p - y[:, None]) ** 2
    new = (q - y[:, None]) ** 2
    mass = w / w.sum()
    diff = ref - new
    stats = intervals(frame, mass, diff)
    stats.update(
        base=mass @ ref,
        brier=mass @ new,
        gain=mass @ diff,
        est_base=mass @ p,
        estimate=mass @ q,
        move=mass @ np.abs(p - q),
        largest=np.abs(p - q).max(0),
    )
    return [
        dict(
            split=split,
            scope=scope,
            ref=a,
            model=b,
            n=len(frame) if scope in ("all", "busy") else w.sum(),
            observed=mass @ y,
            **{k: v[j] for k, v in stats.items()},
        )
        for j, (a, b) in enumerate(pairs)
    ]


def diagnostic(z, d, diag):
    i = z["i"]
    first = I[z["k"]] < 5
    sign = 2 * first.astype(int) - 1
    f = d.iloc[z["r"][i]]
    w = z["w"]
    y = f.win.to_numpy()
    two = z["exact"]
    role = z["role"]
    one = two & np.isin(role, [0, 2])
    geom = z["geom"][i[:, None], z["slot"]]
    holder = geom[:, [1, 3], 3].any(1)

    def difference(site):
        return sign * (site[:, 3] - site[:, 1])

    lead = difference(z["site"])
    start = difference(geom[:, :, 0])
    wrong = difference(geom[:, :, 1])
    obs = []

    def group(scope, key, use, out=y, price=diag["identity"]):
        size = w[use].sum()
        if size < 12:
            return
        weight = w[use] / size
        delta = (out - price)[use]
        effect = intervals(f.iloc[use], weight, delta[:, None])
        obs.append(
            dict(
                split="strict",
                scope=scope,
                model=key,
                n=size,
                observed=weight @ out[use],
                estimate=weight @ price[use],
                residual=weight @ delta,
                **{k: v[0] for k, v in effect.items()},
            )
        )

    for k, tag in enumerate(["trade", "repeat", "separate_loss", "separate_success"]):
        use = two & (role == k)
        group(
            "opening_side_wins",
            tag,
            use,
            np.where(first, y, 1 - y),
            np.where(first, diag["identity"], 1 - diag["identity"]),
        )
        for side in [True, False]:
            group("opening_T" if side else "opening_CT", tag, use & (first == side))
    rows = {"event": lead, "start": start, "other": wrong}
    for cutoff, delta in rows.items():
        for name, keep in dict(
            equal=one,
            no_holder=one & ~holder,
            trade=one & (role == 0),
            separate=one & (role == 2),
            late=one & (z["clock"][i] >= 75),
        ).items():
            for label, mask in dict(CT_nearer=delta >= 400, T_nearer=delta <= -400, similar=abs(delta) < 400).items():
                group(cutoff + "_" + name, label, keep & mask)
    for tag, use in dict(
        carrier_down=one & holder, not_carrier=one & ~holder, trade=one & (role == 0), parallel=one & (role == 2)
    ).items():
        group("equal", tag, use)
    print(
        "equal", w @ one, "nearby sign agreement", np.average(np.sign(lead[one]) == np.sign(start[one]), weights=w[one])
    )

    # Exploratory contrasts chosen after the first fit. Use exactly
    # two gun casualties, with the same first-team-relative count.
    # Residual is observed gap minus the mean paired price difference.
    opening_win = np.where(first, y, 1 - y)
    opening_price = np.where(first, diag["identity"], 1 - diag["identity"])
    grid = read()
    quick = (grid["time"][i] - grid["lead"][i]) <= 64

    def contrast(tag, left, right, result, prob):
        keep = left | right
        code = pd.factorize(f.iloc[keep].series)[0]
        N = code.max() + 1
        total = np.random.default_rng(16).multinomial(N, np.full(N, 1 / N), size=10000)
        effects = []
        denominators = []
        values = []
        for mask in [left, right]:
            weight = w[keep] * mask[keep]
            mass = np.bincount(code, weight, minlength=N)
            effect = np.bincount(code, weight * (result - prob)[keep], minlength=N)
            values.append([np.average(v[mask], weights=w[mask]) for v in (result, prob)])
            effects.append(total @ effect)
            denominators.append(total @ mass)
        ok = (denominators[0] > 0) & (denominators[1] > 0)
        boot = effects[0][ok] / denominators[0][ok] - effects[1][ok] / denominators[1][ok]
        low, high = np.quantile(boot, [0.025, 0.975])
        gap, expected = np.subtract(*values)
        obs.append(
            dict(
                split="strict",
                scope="contrast",
                model=tag,
                n=w[left].sum(),
                ref_n=w[right].sum(),
                observed=gap,
                estimate=expected,
                residual=gap - expected,
                series_low=low,
                series_high=high,
                series_n=N,
            )
        )

    for name, left, right in [("trade_separate", 0, 2), ("repeat_separate", 1, 3)]:
        a = two & (role == left)
        b = two & (role == right)
        contrast(name, a, b, opening_win, opening_price)
        contrast(name + "_within1", a & quick, b & quick, opening_win, opening_price)
        contrast(name + "_over1", a & ~quick, b & ~quick, opening_win, opening_price)
    contrast("trade_fast_slow", one & (role == 0) & quick, one & (role == 0) & ~quick, opening_win, opening_price)
    contrast("CT_nearer_T_nearer", one & (lead >= 400), one & (lead <= -400), y, diag["identity"])
    contrast("lost_carrier", one & holder, one & ~holder, y, diag["identity"])
    contrast("lost_carrier_vs_held", one & holder, one & ~holder & z["geom"][i, :, 3].any(1), y, diag["identity"])
    group("equal", "held_survived", one & ~holder & z["geom"][i, :, 3].any(1))
    group("equal", "no_holder", one & ~z["geom"][i, :, 3].any(1))
    return obs


def score():
    from order16 import weights

    d = development()[0]
    with np.load(file("base")) as f:
        z = dict(f)
    out = []
    for split in SPLITS:
        with np.load(file(split)) as f:
            r = f["r"]
            p = {k: f[k] for k in f if k not in ("r", "weight", "tail") and not k.startswith("diag_")}
            diag = {k[5:]: f[k] for k in f if k.startswith("diag_")}
            weight, tail = f["weight"], f["tail"]
        q = np.isin(z["r"], r)
        np.testing.assert_array_equal(z["r"][q], r)
        for name, m in dict(all=r >= 0, busy=weight >= 0.2).items():
            fr = d.iloc[r[m]]
            out += compare(split, name, fr, weights(fr), {k: v[m] for k, v in p.items()})
        focus = q[z["i"]]
        i = z["i"][focus]
        w = z["w"][focus]
        two = z["exact"][focus]
        equal = two & (z["cell"][i] == 7)
        check = dict(two_guns=i >= 0, only_two=two, equal=equal, more=~two)
        if split == "strict":
            check.update(unique=two & z["untied"][focus], late=two & (z["clock"][i] >= 75), imbalanced=two & ~equal)
        for name, m in check.items():
            out += compare(split, name, d.iloc[z["r"][i[m]]], w[m], {k: v[m] for k, v in diag.items()})
        if split == "strict":
            out += diagnostic(z, d, diag)
        out.append(
            dict(
                split=split,
                scope="audit",
                n=len(r),
                model="exact_two",
                estimate=weight.mean(),
                observed=w @ two / len(r),
                max_fallback=tail.max(),
                mean_fallback=tail.mean(),
            )
        )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "tidetail.csv", index=False, float_format="%.12f")
    print(
        df.query("split=='strict' and scope in ['all','equal','only_two'] and ref in ['identity','role']")[
            ["scope", "ref", "model", "base", "brier", "gain", "series_low", "series_high", "n"]
        ]
        .round(8)
        .to_string(index=False)
    )
    print(
        df.query("scope in ['event_equal','start_equal','opening_side_wins','other_equal']")[
            ["scope", "model", "n", "observed", "estimate", "residual", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=int, choices=range(4))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if opt.extract is not None:
        extract(opt.extract)
    elif opt.prepare:
        prep()
    elif opt.split:
        fit(opt.split)
    else:
        if not opt.score:
            for j in range(4):
                if not file("positions-" + str(j)).exists():
                    extract(j)
            prep()
            for s in SPLITS:
                fit(s)
        score()
