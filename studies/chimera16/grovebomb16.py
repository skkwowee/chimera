"""Development-only C4 telemetry at exact preplant firearm injury ticks.

Use deltagrid16 landmarks, which require live support on both sides.
Parse inventory, active C4 and zone at impact. Unknown ground position
remains unknown. Use static navigation footprints for both sites and
assign observed plants to the closer footprint by event XYZ. Target
0 means no completed plant within 20 seconds, including early endings.
The conditional site diagnostic scores only eventual 20-second plants.
The outside subset excludes active C4 or a carrier inside a bomb zone.

Every fit excludes held teams, tournament and map. Shared site logits
predict directly or condition on two-second casualties during training
and integrate held, independently forecast individual losses at test.
Win scores use fordhelp16 with a joint one-step coefficient update.
Rotate the carrier among living attackers for a same-status control.
Windows can overlap. First means first eligible injury per round or
first threshold crossing for alerts. Intervals resample fixed scores.
Only the observed inventory and geometry fields are safe as inputs.
The private archive also contains outcome labels and held predictions.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from exactbridge16 import partners
from fireclock16 import DemoParser, sources
from gapfresh16 import rotate
from gapradar16 import sites
from history16 import DEST, OUT, development
from leanwarn16 import first
from order16 import weights
from pairpaths16 import graph
from reefhelp16 import flash
from scipy.optimize import minimize
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.special import expit, softmax
from zones16 import ZONE

ROOT = OUT / "grovebomb_local"
OFF = np.array([-32, -1, 0])


def pull(d, z):
    ROOT.mkdir(exist_ok=True)
    frame = d.iloc[z["r"]].reset_index(drop=True)
    keys = (frame.series.astype(str) + "/" + frame.demo).groupby(frame.series.astype(str) + "/" + frame.demo).indices
    jobs = {k: p for p, k in sources() if k in keys}
    assert len(jobs) == len(keys) == 83
    for m, (key, ids) in enumerate(keys.items()):
        dest = ROOT / (key.replace("/", "_") + ".npz")
        if dest.exists():
            continue
        t = z["tick"][ids]
        start = z["start"][ids]
        times = t[:, None] + OFF
        assert (times >= start[:, None]).all()
        tab = DemoParser(str(jobs[key])).parse_ticks(
            ["team_num", "health", "inventory", "active_weapon_name", ZONE],
            ticks=np.unique(np.r_[start, times.ravel()]).tolist(),
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        tab["carry"] = tab.inventory.apply(lambda items: isinstance(items, list) and "C4 Explosive" in items)
        tab["equipped"] = tab.active_weapon_name.fillna("").str.lower().isin(["c4 explosive", "c4"])
        x = np.zeros((len(t), len(OFF), 10, 4), "f")
        for s in np.unique(start):
            f = tab.loc[s]
            order = [j for team in (2, 3) for j in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
            assert len(order) == 10
            take = start == s
            rec = tab.reindex(pd.MultiIndex.from_product([times[take].ravel(), order]))
            x[take] = (
                rec[["health", "carry", "equipped", ZONE]].to_numpy(dtype="f", na_value=0).reshape(-1, len(OFF), 10, 4)
            )
        np.testing.assert_array_equal(x[:, -1, :, 0], z["x"][ids, -1, :, 5])
        np.savez(dest, ids=ids, tick=t, x=x)
        print(m, len(ids), int(x[:, -1, :, 1].sum()), flush=True)


def history(d, z):
    n = len(z["r"])
    frame = d.iloc[z["r"]].reset_index(drop=True)
    x = np.zeros((n, len(OFF), 10, 4), "f")
    labels = np.full((n, 4), np.nan)
    names = frame.series.astype(str) + "_" + frame.demo
    for key, ids in frame.groupby(names).indices.items():
        with np.load(ROOT / (key + ".npz")) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            np.testing.assert_array_equal(f["tick"], z["tick"][ids])
            x[ids] = f["x"]
        events = np.load(DEST / "clock_local" / (key + ".npy"))
        labels[ids] = events[frame["round"].to_numpy()[ids] - 1]
    np.testing.assert_array_equal(x[:, -1, :, 0], z["x"][:, -1, :, 5])
    carried = (x[:, :, :, 1] > 0) & (x[:, :, :, 0] > 0)
    assert not carried[:, :, 5:].any() and carried.sum(2).max() == 1
    delay = (labels[:, 0] + z["start"] - z["tick"]) / 64
    assert np.all(~np.isfinite(delay) | (delay > 0))
    pos = z["x"][:, [1, -1], :, :3]
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    path = np.zeros((n, 2, 2, 10))
    center = np.zeros((n, 2, 3))
    goal = np.full((n, 2), np.inf)
    for m, ids in frame.groupby("map").indices.items():
        tree, adj = graph(root / "navs" / f"de_{m}.json")
        gap, node = tree.query(pos[ids])
        for s, anchor in enumerate(sites(m, tree.data, info["de_" + m])):
            lookup = cKDTree(tree.data[anchor])
            center[ids, s] = tree.data[anchor].mean(0)
            direct = lookup.query(pos[ids])[0]
            route = dijkstra(adj.T, indices=anchor, min_only=True)[node]
            path[ids, s] = np.where((gap < 180) & np.isfinite(route), np.maximum(route, direct), direct)
            sub = ids[np.isfinite(delay[ids])]
            goal[sub, s] = lookup.query(labels[sub, 1:])[0]
    target = np.where((delay <= 20) & (delay > 0), 1 + goal.argmin(1), 0)
    print("labels", np.bincount(target), np.sum(goal[target > 0].min(1) > 300), flush=True)
    zone = (x[:, -1, :, 3] > 0) & z["live"]
    active = (x[:, -1, :, 2] > 0) & z["live"]
    return dict(
        carry=carried[:, -1],
        before=carried[:, -2],
        old=carried[:, 0],
        zone=zone,
        active=active,
        path=path,
        center=center,
        target=target,
        delay=delay,
        offset=goal.min(1),
    )


def features(z, o):
    x = z["x"][:, -1]
    n = len(x)
    u = np.arange(n)
    live = z["live"]
    left = live.copy()
    left[:, 5:] = False
    right = live & ~left
    aim = np.exp(-degrees(x) / 20)
    clear = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    sight = (0.1 + 0.9 * aim) * np.maximum(clear, 0.7 * z["line"][:, :2].mean(1))
    route = o["path"][:, :, 1]
    prox = live[:, None] * np.exp(-route / 750)
    movement = ((o["path"][:, :, 0] - route) / 120).clip(-1, 1)
    diff = o["center"][:, :, None, :2] - x[:, None, :, :2]
    bearing = np.arctan2(diff[:, :, :, 1], diff[:, :, :, 0])
    face = np.cos(bearing - np.deg2rad(x[:, None, :, 3]))
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=-1) / 750)
    current = o["carry"]
    on = current.any(1)
    zone = o["zone"]
    tp = (prox * left[:, None]).sum(2)
    dp = (prox * right[:, None]).sum(2)
    time = (z["tick"] - z["start"]) / 64
    late = np.exp((time.clip(max=115) - 115) / 22)

    def stack(*items):
        return np.stack([np.broadcast_to(y[:, None] if y.ndim == 1 else y, (n, 2)) for y in items], 2).astype(float)

    shared = [time, late, time**2, (z["i"] < 5), z["dmg"], tp - dp, tp * dp]
    for group in (left, right):
        press = group[:, None] * prox
        shared.extend(
            [
                group.sum(1),
                ((x[:, :, 5] / 100) * group).sum(1),
                ((x[:, :, 7] / 5000) * group).sum(1),
                press.sum(2),
                press.max(2),
                (press * zone[:, None]).max(2),
                (press * movement).sum(2),
                (press * face).sum(2),
                (press * late[:, None, None]).sum(2),
                (press * sight.max(1)[:, None]).max(2),
            ]
        )
    common = stack(*shared)
    prev = o["before"]
    lost = prev.any(1) & ~on
    holding = stack(on, on * late, lost, (prev & ~live).any(1), o["active"].any(1))

    def marked(flag):
        k = flag.argmax(1)
        c = flag.any(1)
        distance = route[u, :, k]
        access = prox[u, :, k]
        past = movement[u, :, k]
        front = face[u, :, k]
        teammate = left & ~flag
        sep = near[u, k]
        danger = right * sight[u, :, k]
        guard = teammate * sight[u].max(2)
        same = stack(
            access,
            access**2,
            distance / 2000,
            access * late[:, None],
            zone[u, k] * 1.0,
            access * zone[u, k, None],
            tp * access,
            dp * access,
            past,
            past * access,
        )
        spacing = stack(
            k == z["i"],
            k == z["j"],
            x[u, k, 5] / 100,
            x[u, k, 7] / 5000,
            (sep * teammate).max(1),
            (sep * right).max(1),
            front,
            front * access,
            danger.max(1),
            danger.sum(1),
            danger.max(1)[:, None] * access,
            (guard * sep).max(1),
            (sight[u, k] * right).max(1),
            (prox * teammate[:, None]).max(2) * access,
        )
        return same * c[:, None, None], spacing * c[:, None, None]

    other = np.zeros_like(current)
    other[u, rotate(left)[u, current.argmax(1)]] = on
    assert (other.sum(1) == on).all() and not (other & ~left).any()
    direct, space = marked(current)
    wrong, peer = marked(other)
    groups = dict(team=common, status=holding, position=direct, spacing=space, wrong=wrong, peer=peer)

    def flatten(block):
        # Order by descending T proximity. Site labels are never inputs.
        return block[u[:, None], np.argsort(-tp, axis=1)].reshape(n, -1)

    return groups, {k: flatten(v) for k, v in groups.items()}


CASES = dict(
    team=["team"],
    status=["team", "status"],
    carrier=["team", "status", "position"],
    full=["team", "status", "position", "spacing"],
    wrong=["team", "status", "wrong", "peer"],
)


def burden(z):
    # Same held GPU risks as the count benchmark. Forecast all 36 pairs
    # of 2-second loss counts. Observed losses enter training only.
    from fordhelp16 import archive, mass

    with archive(z, "estuarynet-strict-mechanics") as f:
        p = f["player224"][:, :, 0].astype(float) * z["live"]
    bits = np.unpackbits(np.arange(32, dtype="uint8")[:, None], axis=1).sum(1)
    mat = bits[:, None] == np.arange(6)
    t = mass(p[:, :5]) @ mat
    c = mass(p[:, 5:]) @ mat
    prob = (t[:, :, None] * c[:, None, :]).reshape(len(p), 36)
    np.testing.assert_allclose(prob.sum(1), 1)
    count = z["live"].reshape(-1, 2, 5).sum(2)
    loss = (z["died"] <= 128).reshape(-1, 2, 5).sum(2)
    nt, nc = np.indices((6, 6)).reshape(2, 36)
    remain = count[:, None, :] - np.stack([nt, nc], 1)
    catalog = np.concatenate([count[:, None, :] - remain, remain <= 0, remain == 1], axis=2) * 2.0
    actual = catalog[np.arange(len(p)), loss[:, 0] * 6 + loss[:, 1]]
    return actual, prob, catalog


def plants(d, z, o, groups):
    # Shared coefficients across sites, one logit per site and zero for no plant.
    r = z["r"]
    labels = np.eye(3)[o["target"]][:, 1:]
    pred = {key: np.full((len(r), 3), np.nan) for key in CASES}
    actual, prob, catalog = burden(z)
    pred.update({"risk_" + key: np.full((len(r), 3), np.nan) for key in CASES})
    for a, b in partners(d, r, 0, "both", True):
        features = {}
        for key, block in groups.items():
            tr = block[a]
            features[key] = ((block - tr.mean((0, 1))) / tr.std((0, 1)).clip(0.08)).clip(-6, 6)
        for key, names in CASES.items():
            for use in (False, True):
                xx = np.concatenate([np.ones((len(r), 2, 1))] + [features[k] for k in names], 2)
                mat = xx[a].reshape(2 * a.sum(), -1)
                if use:
                    mat = np.c_[mat, actual[a].repeat(2, axis=0)]
                reg = np.eye(mat.shape[1]) * 65
                reg[0, 0] = 0
                pre = np.linalg.inv(np.linalg.cholesky(mat.T @ mat * 0.07 + reg)).T
                reduced = mat @ pre
                target = reduced.T @ labels[a].ravel()
                l2 = pre.T @ reg @ pre

                def obj(w, x=reduced, t=target, l2=l2):
                    logits = (x @ w).reshape(-1, 2)
                    p = np.exp(logits)
                    den = 1 + p.sum(1)
                    penalty = l2 @ w
                    return np.log(den).sum() - t @ w + 0.5 * w @ penalty, x.T @ (p / den[:, None]).ravel() - t + penalty

                model = minimize(
                    obj, np.zeros(len(reg)), jac=True, method="L-BFGS-B", options=dict(ftol=1e-10, maxiter=120)
                )
                assert model.success and abs(model.jac).max() < 0.03
                coef = pre @ model.x
                if use:
                    logit = (xx[b] @ coef[:-6])[:, None, :] + (catalog[b] @ coef[-6:])[:, :, None]
                    cls = softmax(np.concatenate([np.zeros((b.sum(), 36, 1)), logit], 2), axis=2)
                    pred["risk_" + key][b] = (cls * prob[b, :, None]).sum(1)
                else:
                    pred[key][b] = softmax(np.c_[np.zeros(b.sum()), xx[b] @ coef], axis=1)
    assert all(np.isfinite(p).all() for p in pred.values())
    return pred


def win(d, h, z, groups):
    # Rebuild the exact 10-player count payoff before adding C4 terms.
    from deltavalue16 import context
    from estuaryvalue16 import standard, variants
    from fordhelp16 import away, load, mass, role_mass
    from inletrole16 import fit, intercept

    _, role, probs, nets = load(z)
    raw, here, geo, vital, _ = context(d, h, z)
    pool, _ = variants(z)
    r = z["r"]
    n = len(r)
    u = np.arange(n)
    winner = d.win.to_numpy(float)
    sign = np.where(z["j"] < 5, 1.0, -1.0)
    rr, f = np.indices((5, 4))
    pair = np.stack([f % 2, f // 2], axis=2)
    support = np.eye(5)[rr][:, :, 1:]
    cross = (pair[:, :, :, None] * support[:, :, None, :]).reshape(5, 4, -1)
    costs = np.concatenate([3 * pair, 2 * support, cross], axis=2).astype(float)
    dead = z["died"] <= 128
    fate = dead[u, z["i"]].astype(int) + 2 * dead[u, z["j"]]
    terms = away(z)[:, :, :4]
    actual = np.c_[sign[:, None] * costs[role, fate], (terms * dead[:, :, None]).sum(1)]
    net = nets["mechanics"]
    table = role_mass(z, probs, net)
    grid = (np.arange(256)[:, None] >> np.arange(8)) & 1
    pred = {key: np.full(n, np.nan) for key in ["count", *CASES]}
    for step, (aa, bb) in enumerate(partners(d, np.arange(len(d)), 0, "both", True)):
        a, b = aa[r], bb[r]
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        co = fit(intercept((train - mu) / sd), winner[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
        base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
        beta = fit(base[a], winner[r[a]], 140, prior[a])
        x = np.c_[base, 0.2 * standard(pool["focal"], a), 0.2 * standard(pool["away"], a)]
        train = np.c_[x[a], actual[a]]
        eta = prior + base @ beta
        p = expit(eta[a])
        fisher = train.T @ (train * (p * (1 - p))[:, None])
        fisher.flat[:: len(fisher) + 1] += 140
        fisher[0, 0] -= 140
        width = x.shape[1]
        end = width + costs.shape[-1]
        size = train.shape[1]
        xtr = np.ascontiguousarray(train)
        origin = np.zeros(size)
        origin[: len(beta)] = beta
        reg = np.full(size, 140.0)
        reg[0] = 0
        pre = np.linalg.inv(np.linalg.cholesky(fisher)).T

        def obj(w, pre=pre, origin=origin, xtr=xtr, reg=reg, a=a, eta=eta):
            dc = pre @ w
            fitted = dc + origin
            logit = eta[a] + xtr @ dc
            target = winner[r[a]]
            value = np.logaddexp(0, logit).sum() - target @ logit + 0.5 * ((fitted * reg) @ fitted)
            grad = xtr.T @ (expit(logit) - target) + reg * fitted
            return value, grad @ pre

        opt = minimize(obj, np.zeros(size), jac=True, method="L-BFGS-B", options=dict(ftol=1e-10, maxiter=50))
        assert opt.success and np.abs(opt.jac).max() < 0.01
        delta = pre @ opt.x
        p = expit(eta[a] + xtr @ delta)
        # Single joint Newton update around the converged benchmark.
        # Every coefficient can adjust. The base Hessian is shared.
        extra = []
        slots = {}
        pos = size
        for key, val in groups.items():
            slots[key] = np.arange(pos, pos + val.shape[1])
            extra.append(0.2 * standard(val, a))
            pos += val.shape[1]
        extra = np.column_stack(extra)
        train = np.c_[xtr, extra[a]]
        fisher = train.T @ (train * (p * (1 - p))[:, None])
        fisher.flat[:: pos + 1] += 140
        fisher[0, 0] -= 140
        gradient = train.T @ (winner[r[a]] - p)
        gradient[:size] = 0
        index = z["index"][b]
        ids = u[b]
        weights_other = mass(net[ids[:, None], index])
        away_terms = terms[ids[:, None], index]
        for name, blocks in dict(count=[], **CASES).items():
            theta = delta.copy()
            start = eta[b].copy()
            if blocks:
                active = np.concatenate([np.arange(size)] + [slots[g] for g in blocks])
                change = np.linalg.solve(fisher[np.ix_(active, active)], gradient[active])
                theta += change[:size]
                start += extra[b][:, active[size:] - size] @ change[size:]
            local = sign[b] * (start + x[b] @ theta[:width])
            focal = local[:, None, None] + costs @ theta[width:end]
            burden = sign[b, None] * ((away_terms @ theta[end:]) @ grid.T)
            value = expit(focal[:, :, :, None] + burden[:, None, None, :])
            score = np.einsum("ijk,ijkl,il->i", table[b], value, weights_other)
            pred[name][b] = np.where(sign[b] > 0, score, 1 - score)
        if step % 25 == 0:
            print("win", step, flush=True)
    with np.load(OUT / "fordhelp-local.npz") as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(z[key], f[key])
        np.testing.assert_allclose(pred["count"], np.where(sign > 0, f["count"], 1 - f["count"]), atol=2e-7)
    return pred


def report(d, z, o, p, scores):
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    t = o["target"]
    y = d.win.to_numpy(float)[r]
    planted = t > 0
    carry = o["carry"]
    active = o["active"].any(1)
    zone = (carry & o["zone"]).any(1)
    outside = ~active & ~zone
    team = z["live"][:, :5].sum(1)
    u = np.arange(len(t))
    start = np.zeros(len(t), bool)
    start[first(r >= 0, r, z["tick"])] = True
    rows = []
    for scope, sel in dict(
        all=u >= 0,
        first=start,
        multiple=(team >= 2) & carry.any(1),
        outside=outside,
        first_outside=outside & start,
        not_nuke=frame["map"].to_numpy() != "nuke",
        uncarried=~carry.any(1),
        late=(z["tick"] - z["start"] >= 64 * 70),
    ).items():
        sub = frame[sel]
        w = weights(sub)
        rows.append(
            dict(
                section="audit",
                scope=scope,
                n=sel.sum(),
                rounds=len(np.unique(r[sel])),
                carrier=carry[sel].sum(),
                equipped=active[sel].sum(),
                inside=zone[sel].sum(),
                plant=planted[sel].sum(),
                site0=(t[sel] == 1).sum(),
                site1=(t[sel] == 2).sum(),
                far=((o["offset"][sel] > 300) & planted[sel]).sum(),
            )
        )
        for task in ("plant", "site", "win", "conditional"):
            targets = y if task == "win" else planted
            m = sel & planted if task == "conditional" else sel
            f = frame[m]
            w = weights(f)
            checks = [
                ("team", "status"),
                ("team", "full"),
                ("status", "carrier"),
                ("carrier", "full"),
                ("wrong", "full"),
            ]
            if task == "win":
                checks.extend([("count", "team"), ("count", "carrier"), ("count", "full")])
                pred = scores
            else:
                checks.extend(
                    [("risk_" + a, "risk_" + b) for a, b in checks] + [("team", "risk_team"), ("full", "risk_full")]
                )
                pred = p
            if scope not in ("all", "first"):
                keep = (
                    [("count", "full"), ("count", "carrier")]
                    if task == "win"
                    else [("risk_team", "risk_full"), ("risk_wrong", "risk_full")]
                )
                checks = [pair for pair in checks if pair in keep]
            for ref, key in checks:

                def loss(q, task=task, m=m, targets=targets):
                    if task == "conditional":
                        return (q[m, 1] / q[m, 1:].sum(1) - (t[m] == 1)) ** 2
                    if task == "site":
                        return ((q[m] - np.eye(3)[t[m]]) ** 2).sum(1)
                    prob = q[m] if task == "win" else 1 - q[m, 0]
                    return (prob - targets[m]) ** 2

                old = loss(pred[ref])
                new = loss(pred[key])
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        task=task,
                        ref=ref,
                        model=key,
                        n=len(f),
                        base=w @ old,
                        brier=w @ new,
                        gain=w @ (old - new),
                        **compare(f, old - new, w),
                    )
                )
    for name in ("team", "risk_team", "risk_carrier", "risk_full", "risk_wrong"):
        loc = p[name][:, 1:]
        peak = loc.max(1)
        for origin, m in (("all", u >= 0), ("outside", outside)):
            for cut in (0.4, 0.6):
                idx = first((peak >= cut) & m, r, z["tick"])
                right = t[idx] == 1 + loc[idx].argmax(1)
                delay = o["delay"][idx][right]
                rows.append(
                    dict(
                        section="call",
                        scope=origin,
                        model=name,
                        n=len(idx),
                        threshold=cut,
                        forecast=peak[idx].mean(),
                        correct=right.sum(),
                        observed=right.mean(),
                        wrong=((~right) & planted[idx]).sum(),
                        absent=(~planted[idx]).sum(),
                        lead5=(delay >= 5).sum(),
                        lead10=(delay >= 10).sum(),
                        median=np.median(delay),
                    )
                )
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "grovebomb.csv", index=False, float_format="%.9f")
    print(
        tab.loc[
            tab.scope.isin(["all", "first"]) & tab.ref.isin(["count", "risk_team", "risk_wrong", "risk_carrier"]),
            ["scope", "task", "ref", "model", "base", "brier", "gain", "series_low", "series_high"],
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d, h = development()[:2]
    z = read()
    pull(d, z)
    o = history(d, z)
    groups, flat = features(z, o)
    p = plants(d, z, o, groups)
    temp = OUT / "grovebomb-temp-local.npz"
    np.savez_compressed(
        temp, r=z["r"], tick=z["tick"], carried=o["carry"], **o, **{"plant_" + k: v for k, v in p.items()}
    )
    temp.replace(OUT / "grovebomb-local.npz")
    print("plant", [(k, np.mean(((v - np.eye(3)[o["target"]]) ** 2).sum(1))) for k, v in p.items()], flush=True)
    scores = win(d, h, z, flat)
    np.savez_compressed(OUT / "grovebomb-win-local.npz", r=z["r"], tick=z["tick"], **scores)
    report(d, z, o, p, scores)


if __name__ == "__main__":
    main()
