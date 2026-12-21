"""One-second forecasts of crossing fire, development replays only.

Three historical clocks per regular pause at -2, -1.5 and -1 seconds.
Retain every player alive at each forecast point. A target dying before
the one-second label cannot then be under simultaneous threats. Rounds
in this archive lasted long enough to supply the enclosing pause; the
observed base rate is conditional on that sampling. Neither a player's
future survival nor intervening behavior is a predictor.

Project four common target paths and two paths for each rival. Freeze
stance and current smoke/flash conditions. A ray is a speculative opening,
not verified movement, weapon accuracy, attention or actual perception.
Replay labels use potential sight with static geometry, FOV, smoke and
flash, plus a loaded gun without a reload. The wide outcome asks for
at least 60 degrees between the strongest threat and another such rival.
All projections and control inputs use only forecast-time information.

Fit penalized logistic models by pooling identical discretized inputs.
The static control uses range, aim, proxy gun readiness and the stationary
torso projection, plus low HP, motion and recent damage/firing. Motion
adds shared forward-path scores. Reverse rewinds motion. Split treats
each observer's target path independently, using static angular spread.
Swap cycles gun readiness, flash and aim among living opponents while
retaining positions. Lag uses older aim, dry drops smoke/flash penalties
on the added block, and neutral drops aim/weapon penalties. Plain uses
only a forward score. Other transfers scores to the next living teammate.
Training excludes both competing teams, map and tournament.

First alarms per round choose the highest probability at the first
eligible threshold crossing. Clean excludes forecast-time incoming
ready views, personal gunfire and injury in the preceding half second.
Fresh excludes existing pincers. Final uses just the last historical
clock. Early death means the named player died by the +1s label.
As a competing-risk check on subjects with two or more live rivals,
predict death by +1s and first death of this player in ticks 33..64.
Add just the wide-angle score to the motion model for these outcomes.
Brier gains are relative to the listed reference; intervals resample
series with predictions fixed. No adjustment for exploration.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from firstrike16 import I, J
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene

TIMES = (-5, -4, -3)
A, B = np.array(list(combinations(range(5), 2))).T


def norm(a):
    return np.linalg.norm(a, axis=-1)


def make_cache(d, h):
    path = OUT / "prismcover-rays-local.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["times"], TIMES)
            return z["projected"], z["paths"]
    p = np.zeros((len(TIMES), len(d), 10, 2, 4, 3), dtype="f")
    bank = np.zeros((len(TIMES), len(d), 50, 2, 4, 2), bool)
    for name, ix in d.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        for u, k in enumerate(TIMES):
            x = h[ix, k]
            live = x[:, :, 5] > 0
            r, e = np.where(live[:, I] & live[:, J])
            i, j = I[e], J[e]
            eye = x[:, :, :3].copy()
            body = eye.copy()
            eye[:, :, 2] += 64 - 18 * x[:, :, 11]
            body[:, :, 2] += 45 - 14 * x[:, :, 11]
            step = x[:, :, :3] - h[ix, k - 1, :, :3]
            step[:, :, 2] = 0
            step *= np.minimum(1, 125 / norm(step).clip(min=1))[:, :, None]
            perp = step[:, :, [1, 0, 2]].copy()
            perp[:, :, 0] *= -1
            offset = 1.6 * np.stack([step * 0, step, (step + perp) * 0.7071, (step - perp) * 0.7071], axis=2)
            for l, sgn in enumerate([1, -1]):
                move = sgn * offset
                go = live[:, :, None] & (norm(move) > 0)
                for pos in (eye, body):
                    valid = np.where(go)
                    a = pos[valid[0], valid[1]]
                    go[valid] = clear(scene, a, a + move[valid])
                move *= go[:, :, :, None]
                p[u, ix, :, l] = x[:, :, None, :3] + move
                for a in range(4):
                    for b in range(2):
                        if l and not (a or b):
                            bank[u, ix[r], e, l, a, b] = bank[u, ix[r], e, 0, 0, 0]
                            continue
                        bank[u, ix[r], e, l, a, b] = clear(scene, eye[r, i] + move[r, i, b], body[r, j] + move[r, j, a])
        print(name, "paths", flush=True)
        del mesh, scene, tri
    np.testing.assert_array_equal(
        bank[:, :, :, 0, 0, 0],
        np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:, TIMES][:, :, I, J, 0].transpose(1, 0, 2),
    )
    np.savez(path, times=TIMES, projected=p, paths=bank)
    return p, bank


def status(h, kit, views, k):
    x = h[:, k]
    side = np.arange(10) // 5
    live = x[:, :, 5] > 0
    opposing = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    gun = (kit[:, k, :, 0] >= 4) & (kit[:, k, :, 1] > 0) & (kit[:, k, :, 2] == 0)
    ready = views["possible"][:, k] & gun[:, :, None] & opposing
    return live, gun, ready


def labels(h, kit, views, k):
    # Label separately to ensure the only quantities carried to
    # evaluation are post-forecast outcomes and actor identifiers.
    _, _, ready = status(h, kit, views, k)
    total = ready.sum(1)
    r, j = np.where(total >= 2)
    diff = h[r, k, :, :3] - h[r, k, j, None, :3]
    length = norm(diff)
    diff /= length[:, :, None].clip(min=1)
    aim = np.exp(-degrees(h[:, k])[r, :, j] / 15)
    rank = (0.2 + 0.8 * aim) * (0.5 + 0.5 * np.exp(-length / 1000))
    i = (rank * ready[r, :, j]).argmax(1)
    gap = 1 - (diff * diff[np.arange(len(r)), i, None, :]).sum(2)
    wide = np.zeros_like(total, bool)
    wide[r, j] = (gap * ready[r, :, j]).max(1) >= 0.5
    return ready, total >= 2, wide


def clean_mask(d):
    # No personal firearm discharge or HP injury in the previous
    # half second through the forecast tick, by actual log.
    out = np.ones((len(TIMES), len(d), 10), bool)
    log = np.load(OUT / "popfire-local.npz")["events"]
    for (s, name), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{s}_{name}.npz")["rounds"]
        for rnd, sub in d.iloc[ix].groupby("round").indices.items():
            u = ix[sub]
            a, b = np.searchsorted(log[:, 0], [u.min(), u.min() + 1])
            _, tick, i, j, gun, kind, damage = log[a:b].T
            cutoff = bounds[rnd - 1, 0] + 64 * d.seconds.to_numpy()[u]
            who = np.where((kind == 2) & (gun > 0), i, np.where((kind == 0) & (damage > 0), j, -1))
            for t, k in enumerate(TIMES):
                age = cutoff[:, None] + 32 * (k + 1) - tick
                v, w = np.where((age >= 0) & (age < 32) & (who >= 0))
                out[t, u[v], who[w]] = False
    return out


def design(h, kit, views, k, projected, paths, live, r, j):
    # Four subject options are shared by the two observers; associated
    # rays are averaged over the rivals' stop/continue choices.
    _, gun, _ = status(h, kit, views, k)
    x = h[:, k]
    aim = np.exp(-degrees(x) / 30)
    old = np.exp(-degrees(h[:, k - 1]) / 30)
    perm = rotate(live)
    flash = views["flash"][:, k] > 0
    smoke = views["smoke"][:, k]
    n = len(r)
    out = {
        key: np.zeros((n, 2), dtype="f")
        for key in ("static", "motion", "reverse", "swap", "split", "lag", "dry", "neutral")
    }
    out["power"] = np.zeros((n, 2), dtype="f")
    for low in range(0, n, 12000):
        s = slice(low, min(n, low + 12000))
        row = r[s, None]
        victim = j[s, None]
        shooter = 5 * (1 - victim // 5) + np.arange(5)
        e = 5 * shooter + victim % 5
        legal = live[row, shooter]
        if not legal.any():
            continue
        wrong = perm[row, shooter]
        tilt = aim[row, shooter, victim]
        close = np.exp(-norm(x[row, shooter, :3] - x[row, victim, :3]) / 1600)
        range_prior = 0.3 + 0.7 * close

        def quality(
            q, angle, ignore=False, row=row, legal=legal, victim=victim, shooter=shooter, range_prior=range_prior
        ):
            strength = legal * (0.3 + 0.7 * gun[row, q]) * (0.12 + 0.88 * angle)
            if not ignore:
                strength *= np.where(flash[row, q], 0.5, 1.0)
            return np.where(ignore | ~smoke[row, shooter, victim], 1.0, 0.25) * range_prior * strength

        q = quality(shooter, tilt)
        choices = dict(
            static=q,
            motion=q,
            reverse=q,
            split=q,
            swap=quality(wrong, aim[row, wrong, victim]),
            lag=quality(shooter, old[row, shooter, victim]),
            dry=quality(shooter, tilt, True),
            neutral=0.4 * legal * range_prior * np.where(smoke[row, shooter, victim], 0.25, 1.0),
        )
        for l in (0, 1):
            rays = paths[row, e, l]
            # 5 potential observers, 4 victim paths, 2 observer paths.
            relative = projected[row, shooter, l, None, :2, :] - projected[row, victim, l, :, None, :]
            relative /= norm(relative)[..., None].clip(min=1)
            # Opponent movement choices are independent given subject path.
            offset = 1 - (relative[:, A, :, :, None, :] * relative[:, B, :, None, :, :]).sum(-1)
            angular = np.clip((offset - 0.20) / 0.5, 0, 1)
            geometric = rays.astype("f") * 0.98 + 0.02
            mass = geometric[:, A, :, :, None] * geometric[:, B, :, None, :]
            path_prob = np.array([0.27, 0.43, 0.15, 0.15], dtype="f")
            source_prob = np.array([0.4, 0.6], dtype="f")
            w = path_prob[:, None, None] * source_prob[None, :, None] * source_prob[None, None, :]
            pair = (mass * w).sum((2, 3, 4))
            wide = (mass * w * angular).sum((2, 3, 4))
            base = mass[:, :, 0, 0, 0]
            if l == 0:
                peak = (q * rays[:, :, 0, 0]).max(1)
                out["power"][s] = peak[:, None]
            spread = angular[:, :, 0, 0, 0]
            sep = (geometric @ source_prob) @ path_prob
            separate = sep[:, A] * sep[:, B]
            for key, actor in choices.items():
                if (key == "reverse") != l:
                    continue
                score = actor[:, A] * actor[:, B]
                if key == "static":
                    p, z = base, base * spread
                elif key == "split":
                    p, z = separate, separate * spread
                else:
                    p, z = pair, wide
                out[key][s, 0] = (score * p).sum(1)
                out[key][s, 1] = (score * z).sum(1)
    return out


def build(d, h):
    proj, paths = make_cache(d, h)
    kit = np.load(OUT / "readystate-local.npy", mmap_mode="r")
    with np.load(OUT / "pastview-local.npz") as z:
        views = dict(z)
    silent = clean_mask(d)
    rows = []
    bank = []
    for u, k in enumerate(TIMES):
        live, _, current = status(h, kit, views, k)
        r, j = np.where(live)
        factors = design(h, kit, views, k, proj[u], paths[u], live, r, j)
        _, pincer, wide = labels(h, kit, views, k + 2)
        if k == -3:
            with np.load(OUT / "focalcover-local.npz") as f:
                check = np.zeros_like(wide)
                check[f["r"], f["j"]] = f["wide"]
                np.testing.assert_array_equal(wide, check)
        assert not (pincer & ~live).any()
        ready = current.sum(1)[r, j]
        clean = silent[u, r, j] & (ready == 0)
        era = np.full(len(r), k)
        survival = h[r, k + 2, j, 5] > 0
        labels_at = dict(pincer=pincer[r, j], wide=wide[r, j])
        late = (h[r, k + 1, j, 5] > 0) & ~survival
        print(k, len(r), [(name, int(y.sum()), int(y[clean].sum())) for name, y in labels_at.items()], flush=True)
        motion = norm(h[r, k, j, :3] - h[r, k - 1, j, :3])
        low = h[r, k, j, 5] < 50
        opp = live.reshape(len(d), 2, 5).sum(2)[r, 1 - j // 5]
        rows.append(
            dict(
                r=r,
                j=j,
                k=era,
                fatal=~survival,
                late=late,
                quiet=silent[u, r, j],
                clean=clean,
                ready=ready,
                survive=survival,
                fast=motion > 75,
                weak=low,
                opp=opp,
                **labels_at,
            )
        )
        bank.append(factors)

    def combine(items):
        return {key: np.concatenate([v[key] for v in items]) for key in items[0]}

    return combine(rows), combine(bank)


def train(d, z, bank):
    # Pool identical discretized predictor cells to refit without
    # random downsampling the rare events. Every held series excludes
    # both teams, its tournament and the current map in training.
    from concurrent.futures import ThreadPoolExecutor

    from scipy.optimize import minimize

    n = len(d)
    groups = list(partners(d, np.arange(n), len(load_forecasts()[0]), "both", True))
    legal = z["opp"] >= 2
    unit = d.groupby(["series", "map"]).ngroup().to_numpy()
    _, first = np.unique(unit, return_index=True)
    folds = []
    held = np.zeros(n, bool)
    for a, b in groups:
        assert (a[first][unit] == a).all()
        assert not held[b].any()
        held |= b
        folds.append((a[first], np.flatnonzero(b[z["r"][legal]])))
    assert held.all()

    def encode(x):
        return np.minimum(24, np.rint(np.log2(1 + x * 1000000))).astype(int)

    base = np.stack(
        [
            np.digitize(bank["power"][:, 0], [0.02, 0.12, 0.35]),
            z["weak"].astype(int),
            z["fast"].astype(int),
            z["quiet"].astype(int),
        ],
        axis=1,
    )
    uu = unit[z["r"][legal]]

    def fit(arg):
        col, endpoint, key = arg
        y = z[endpoint][legal]
        static = encode(bank["static"][:, col])
        competing = endpoint in ("fatal", "late")
        raw = encode(bank["motion" if key == "plain" or competing else key][:, col])
        # Discretized powers of two, with optional static pressure
        # and movement controls shared by all adjusted models.
        cols = [raw] if key == "plain" else [*base.T, static]
        if key not in ("plain", "static"):
            cols.append(raw)
        angle = competing and key not in ("static", "motion")
        if angle:
            angular_key = "motion" if key == "angle" else key
            cols.append(np.digitize(bank[angular_key][:, 1], [0.00025, 0.002, 0.02]))
        codes = np.ravel_multi_index([v[legal] for v in cols], tuple(v.max() + 1 for v in cols))
        _, ids, inv = np.unique(codes, return_index=True, return_inverse=True)
        inv = inv.ravel()
        x = np.column_stack([v[legal][ids] for v in cols]).astype(float)
        m = len(ids)

        def basis(q):
            return [q / 4, np.maximum(0, q - 7) / 4, np.maximum(0, q - 14) / 4]

        spec = [np.ones(m)]
        if key != "plain":
            spec.extend([*(x[:, 0] == k for k in range(1, 4)), *x[:, 1:4].T, *basis(x[:, 4])])
        if key != "static":
            spec.extend(basis(x[:, -2 if angle else -1]))
        if angle:
            spec.extend([x[:, -1], x[:, -1] == 3])
        X = np.column_stack(spec)
        u = uu * m + inv
        count = np.bincount(u, minlength=len(first) * m).reshape(-1, m)
        pos = np.bincount(u, weights=y, minlength=len(first) * m).reshape(-1, m)
        pred = np.zeros(len(y))
        for a, take in folds:
            size = count[a].sum(0)
            hits = pos[a].sum(0)
            used = size > 0
            zeta = X[used]
            trials = size[used]
            responses = hits[used]
            penalty = np.full(X.shape[1], 3.0)
            penalty[0] = 0.0

            def objective(beta, zeta=zeta, trials=trials, responses=responses, penalty=penalty):
                score = zeta @ beta
                reg = penalty * beta
                loss = trials @ np.logaddexp(0, score) - responses @ score + 0.5 * reg @ beta
                grad = zeta.T @ (trials * expit(score) - responses) + reg
                return loss, grad

            start = np.zeros(X.shape[1])
            start[0] = np.log(hits.sum() / size.sum())
            res = minimize(objective, start, jac=True, method="BFGS", options=dict(maxiter=70, gtol=1e-5))
            assert abs(res.jac).max() < 0.001, res.message
            pred[take] = expit(X[inv[take]] @ res.x)
        allp = np.zeros(len(legal))
        allp[legal] = pred
        if not competing:
            assert not z[endpoint][~legal].any()
        best = np.argpartition(-pred, 500)[:500]
        print(
            endpoint,
            key,
            m,
            ((pred - y) ** 2).mean(),
            round(pred.sum(), 1),
            y[best].sum(),
            round(pred[best].sum(), 1),
            flush=True,
        )
        return (endpoint, key), allp

    keys = [k for k in bank if k != "power"] + ["plain"]
    tasks = [(m, endpoint, key) for m, endpoint in enumerate(["pincer", "wide"]) for key in keys]
    tasks.extend(
        (0, endpoint, key) for endpoint in ("fatal", "late") for key in ("static", "motion", "angle", "reverse", "swap")
    )
    with ThreadPoolExecutor(max_workers=2) as jobs:
        return dict(jobs.map(fit, tasks))


def uncertainty(code):
    # Bootstrap sufficient statistics by full series, not player-window.
    n = np.max(code) + 1
    draws = np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)

    def summary(sel, delta):
        total = np.bincount(code[sel], delta, minlength=n)
        size = np.bincount(code[sel], minlength=n)
        den = draws @ size
        effect = (draws @ total) / np.where(den == 0, np.nan, den)
        low, high = np.nanquantile(effect, [0.025, 0.975])
        return dict(series=(size > 0).sum(), low=low, high=high)

    return summary


def report(d, z, pred):
    r, j, k = z["r"], z["j"], z["k"]
    sec = d.seconds.to_numpy()[r] + (k + 1) / 2
    rnd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    code = pd.factorize(d.series)[0][r]
    ci = uncertainty(code)
    all_rows = np.arange(len(r))
    quiet = all_rows[z["clean"]]
    selected = all_rows[k == -3]
    available = {"all": all_rows, "clean": quiet, "final": selected, "fresh": all_rows[z["ready"] < 2]}
    # Wrong named subject is the cyclic next live teammate at the
    # same forecast clock. Teams that have no alternative stay fixed.
    side = j // 5
    seq = len(TIMES) * len(d)
    group = (k + 5) * len(d) + r
    lookup = np.full((seq, 10), -1, int)
    lookup[group, j] = all_rows
    other = rotate(lookup >= 0)
    fake = lookup[group, other[group, j]]
    assert (fake >= 0).all() and (side == side[fake]).all()
    records = []
    for endpoint in ("pincer", "wide"):
        truth = z[endpoint]
        models = {model: p for (name, model), p in pred.items() if name == endpoint}
        models["other"] = models["motion"][fake]
        errors = {name: (p - truth) ** 2 for name, p in models.items()}
        for scope, idx in available.items():
            for ref in models:
                if ref == "motion":
                    continue
                if scope in ("final", "fresh") and ref not in ("static", "swap", "reverse"):
                    continue
                delta = errors[ref][idx] - errors["motion"][idx]
                records.append(
                    dict(
                        section="brier",
                        endpoint=endpoint,
                        scope=scope,
                        n=len(idx),
                        hits=truth[idx].sum(),
                        model="motion",
                        reference=ref,
                        baseline=errors[ref][idx].mean(),
                        value=errors["motion"][idx].mean(),
                        gain=delta.mean(),
                        expected=models["motion"][idx].sum(),
                        **ci(idx, delta),
                    )
                )
        for scope in ("all", "clean", "final"):
            idx = available[scope]
            # First crossing per round with maximum model probability at
            # that time, then lower slot for exact ties. No filtering
            # based on future events, including survival to the endpoint.
            levels = (0.02, 0.05, 0.10) if endpoint == "pincer" else (0.005, 0.01, 0.02)
            for key in ("motion", "static", "swap", "reverse", "neutral", "plain"):
                p = models[key]
                cand = idx[p[idx] >= min(levels)]
                order = np.lexsort((j[cand], -p[cand], sec[cand], rnd[cand]))
                cand = cand[order]
                for level in levels:
                    found = cand[p[cand] >= level]
                    if not len(found):
                        continue
                    chosen = found[np.unique(rnd[found], return_index=True)[1]]
                    hit = truth[chosen]
                    right = chosen[hit]
                    assert z["survive"][right].all()
                    deaths = (~z["survive"][chosen]).sum()
                    records.append(
                        dict(
                            section="first",
                            endpoint=endpoint,
                            scope=scope,
                            model=key,
                            threshold=level,
                            n=len(chosen),
                            hits=len(right),
                            expected=p[chosen].sum(),
                            precision=hit.mean(),
                            early_death=deaths,
                            late_death=z["late"][chosen].sum(),
                            misses=len(chosen) - len(right),
                            clean_hits=z["clean"][right].sum(),
                            was_pincer=(z["ready"][chosen] >= 2).sum(),
                            rounds=np.unique(rnd[idx]).size,
                            event_rounds=np.unique(rnd[idx[truth[idx]]]).size,
                            **ci(chosen, hit.astype(float)),
                        )
                    )
                    if key == "motion" and scope == "clean" and len(right) and level == levels[1]:
                        best = right[p[right].argmax()]
                        print(
                            endpoint,
                            "clean example",
                            d.iloc[r[best]][["series", "demo", "round"]].tolist(),
                            sec[best],
                            int(j[best]),
                            p[best],
                        )
    for endpoint in ("fatal", "late"):
        valid = z["opp"] >= 2
        y = z[endpoint]
        for scope in ("all", "clean"):
            idx = available[scope]
            idx = idx[valid[idx]]
            if endpoint == "late":
                for key in ("static", "motion", "angle", "reverse", "swap"):
                    p = pred[endpoint, key]
                    cand = idx[p[idx] >= 0.05]
                    cand = cand[np.lexsort((j[cand], -p[cand], sec[cand], rnd[cand]))]
                    for level in (0.05, 0.10, 0.15, 0.20):
                        good = cand[p[cand] >= level]
                        if not len(good):
                            continue
                        chosen = good[np.unique(rnd[good], return_index=True)[1]]
                        hit = y[chosen]
                        records.append(
                            dict(
                                section="late_alarm",
                                endpoint=endpoint,
                                scope=scope,
                                model=key,
                                threshold=level,
                                n=len(chosen),
                                hits=hit.sum(),
                                expected=p[chosen].sum(),
                                precision=hit.mean(),
                                early_death=z["fatal"][chosen].sum(),
                                late_death=hit.sum(),
                                misses=len(chosen) - hit.sum(),
                                clean_hits=(hit & z["clean"][chosen]).sum(),
                                rounds=np.unique(rnd[idx]).size,
                                event_rounds=np.unique(rnd[idx[y[idx]]]).size,
                                **ci(chosen, hit.astype(float)),
                            )
                        )
                        if key == "angle" and scope == "clean" and level == 0.10 and hit.any():
                            right = chosen[hit]
                            best = right[p[right].argmax()]
                            print(
                                "late example",
                                d.iloc[r[best]][["series", "demo", "round"]].tolist(),
                                sec[best],
                                int(j[best]),
                                p[best],
                            )
            for ref, model in [("static", "motion"), ("motion", "angle"), ("reverse", "angle"), ("swap", "angle")]:
                first = pred[endpoint, ref][idx]
                second = pred[endpoint, model][idx]
                a = (first - y[idx]) ** 2
                b = (second - y[idx]) ** 2
                records.append(
                    dict(
                        section="competing",
                        endpoint=endpoint,
                        scope=scope,
                        n=len(idx),
                        hits=y[idx].sum(),
                        model=model,
                        reference=ref,
                        baseline=a.mean(),
                        value=b.mean(),
                        gain=(a - b).mean(),
                        expected=second.sum(),
                        **ci(idx, a - b),
                    )
                )
    return pd.DataFrame(records)


def main():
    d, h = development()[:2]
    z, bank = build(d, h)
    pred = train(d, z, bank)
    df = report(d, z, pred)
    df.to_csv(OUT / "prismcover.csv", index=False, float_format="%.10g")
    np.savez(
        OUT / "prismcover-local.npz",
        **z,
        **{
            f"{k}_{key}": v
            for (k, key), v in pred.items()
            if (k in ("pincer", "wide") and key in ("motion", "static", "plain"))
            or (k in ("fatal", "late") and key in ("motion", "angle"))
        },
    )
    print(
        df.query('section=="late_alarm" and scope=="clean" and model=="angle"')[
            ["threshold", "n", "hits", "expected", "early_death"]
        ]
    )
    print(
        df.query('section=="brier" and scope=="all"')[
            ["endpoint", "reference", "baseline", "value", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        df.query('section=="first" and model=="motion"')[
            ["scope", "endpoint", "threshold", "n", "hits", "expected", "early_death", "clean_hits"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
