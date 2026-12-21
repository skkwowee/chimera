"""Which defender of the two original combatants wins the next exchange?

Use the same development landmarks as inlethelp16. At the preplant firearm
injury tick, select all other living members H of the victim's side (even
beyond the initial cohort's 1600-unit search), and all living opponents,
both the original shooter A and guards J. This names potential supporters,
not actual intentions or player knowledge. Outcomes use the earliest gun
damage between H and A/J in either direction through +128 ticks including
the tick A dies. Simultaneous different links, earlier loss of A, round
closure and no contact share the outside category. A nomination is prospective.
A new line means a smoke- and flash-adjusted ray is absent now but
projected with fixed velocity at +16 or +48 ticks, assuming static
smoke, terrain and blindness. Repeated episodes can overlap. No eligibility restriction on any future state.

Fit an outside-choice logit. Uniformly retain up to six legal directed
links per training row, always including a realized one. With m feasible
and k sampled links, the set likelihood given an inside choice is higher
by choose(m,k)/choose(m-1,k-1)=m/k than given the outside choice.
Add log(m/k) to sampled links in training only. Every held forecast uses
all feasible links. Exclude both teams, event and map. Bootstrap fixed
forecasts by series. One vote per injury, first crossing per round.
Exact scores all directed links plus the outside option. Role folds these
into four plus outside. Conditional renormalizes given a first event.
Named additionally assumes knowledge of the role. Late and wait are
outcome diagnostics at >=32 and >=64 ticks. Alarm hits require the exact
directed pair. Alarm victim_loss counts death of the predicted recipient,
by any cause through tick 128. Hit_loss restricts those deaths to hits.
All rays are estimates, not evidence players saw a particular opponent.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from inlethelp16 import sample
from leanwarn16 import first
from reefhelp16 import choose, flash, norm
from scipy.optimize import minimize
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def labels(z):
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(z["r"])
    live = z["live"]
    helper = live & z["ours"] & (np.arange(10) != z["j"][:, None])
    z["helper"] = helper
    away = live & ~z["ours"]
    valid = helper[:, :, None] & away[:, None, :]
    valid |= valid.transpose(0, 2, 1).copy()
    lag = np.full(n, 999)
    tie = np.zeros(n, bool)
    hit = np.zeros(valid.shape, bool)
    shot = np.zeros_like(helper)
    step = shot.copy()
    prior = np.zeros_like(valid)
    death = np.full_like(helper, 999, dtype=int)
    for q, (r, t, a) in enumerate(zip(z["r"], z["tick"], z["i"], strict=True)):
        left, right = np.searchsorted(log[:, 0], [r, r + 1])
        _, ts, i, j, gun, kind, amount = log[left:right].T
        dt = ts - t
        old = (dt >= -32) & (dt <= 0) & (i >= 0)
        shot[q, i[old & (kind == 2) & (gun > 0)]] = True
        step[q, i[old & (kind == 3)]] = True
        dead = (dt > 0) & (dt <= 128) & (j >= 0) & (kind == 1)
        death[q, j[dead]] = dt[dead]
        hurt = (i >= 0) & (j >= 0) & (amount > 0) & (kind == 0) & (gun > 0) & valid[q, i, j]
        m = hurt & old
        prior[q, i[m], j[m]] = True
        m = hurt & (dt > 0) & (dt <= min(128, death[q, a]))
        if m.any():
            lag[q] = dt[m].min()
            at = m & (dt == lag[q])
            hit[q, i[at], j[at]] = True
            if hit[q].sum() > 1:
                hit[q] = False
                tie[q] = True
    assert not (hit & ~valid).any()
    q, i, j = np.where(valid)
    a = z["i"][q]
    h = np.where(helper[q, i], i, j)
    g = np.where(helper[q, i], j, i)
    role = np.where(i == h, np.where(g == a, 3, 4), np.where(g == a, 2, 1))
    assert np.array_equal(np.unique(role), [1, 2, 3, 4])
    observed = hit[q, i, j]
    cls = np.zeros(n, int)
    attacker = np.full(n, -1)
    victim = np.full(n, -1)
    cls[q[observed]] = role[observed]
    attacker[q[observed]] = i[observed]
    victim[q[observed]] = j[observed]
    print(n, len(q), np.bincount(cls), tie.sum(), flush=True)
    z.update(cls=cls, attacker=attacker, victim=victim, tie=tie, lag=lag, death=death)
    return q, i, j, h, g, role, observed, shot, step, prior


def project(d, z, q, i, j, blind):
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (z["tick"] - z["start"]) / 64
    bank = clouds(frame)
    m = frame["map"].to_numpy()[q]
    x = z["x"][:, -1]
    velocity = x[:, :, :3] - z["x"][:, -2, :, :3]
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    body = eye.copy()
    body[:, :, 2] -= 19 - 4 * x[:, :, 11]
    line = np.zeros((len(q), 2, 2), "f")
    # Two players are projected simultaneously from their last 125ms.
    for name in np.unique(m):
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        sel = np.flatnonzero(m == name)
        u, s, t = q[sel], i[sel], j[sel]

        def advance(slot, scale, scene=scene, u=u):
            p = eye[u, slot]
            delta = velocity[u, slot] * scale
            can = norm(delta) > 0
            can[can] = clear(scene, p[can], (p + delta)[can])
            return delta * can[:, None]

        for sign in (0, 1):
            for lag, steps in enumerate((2, 6)):
                length = steps * (1 - 2 * sign)
                start = eye[u, s] + advance(s, length)
                end = body[u, t] + advance(t, length)
                exposed = clear(scene, start, end) & ~blind[u, s]
                active = np.flatnonzero(exposed)
                exposed[active] &= ~obscured(bank, u[active], start[active], end[active])
                line[sel, sign, lag] = exposed
        del scene, mesh, tri, advance
    return line


def design(d, z, parts):
    q, i, j, h, g, role, _, shot, step, prior = parts
    x = z["x"][:, -1]
    a = z["i"][q]
    old = z["x"][:, 1]
    loc = x[:, :, :3]
    near = np.exp(-norm(loc[q, i] - loc[q, j]) / 800)
    face = np.exp(-degrees(x) / 19)
    f = face[q, i, j]
    b = face[q, j, i]
    blind = flash(z)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    seen = z["wall"][:, 1] & ~z["screen"][:, 1] & ~blind[:, :, None]
    ray = seen[q, i, j]
    back = seen[q, j, i]
    attack = f * near
    link = attack * ray
    arm = ready[q, i]

    # Fixed scales for penalized logit. Outside utility is zero.
    def stack(*args):
        return np.column_stack(args).astype("f")

    common = stack(
        np.ones(len(q)),
        np.eye(4)[role - 1],
        near,
        near**2,
        f,
        b,
        f * b,
        attack,
        b * near,
        ray,
        back,
        f * ray,
        b * back,
        link,
        arm,
        arm * link,
        blind[q, i],
        blind[q, j],
        x[q, i, 7] / 5000,
        x[q, i, 5] / 100,
        shot[q, i],
        shot[q, j],
        step[q, i],
        step[q, j],
        prior[q, i, j],
        prior[q, j, i],
        degrees(old)[q, i, j] / 150,
        z["live"][q, z["j"][q]],
        h == z["chosen"][q],
    )
    moving = project(d, z, q, i, j, blind)
    z["opening"] = ~ray & (moving[:, 0].max(1) > 0)
    lookup = np.full((len(x), 10, 10), -1, int)
    lookup[q, i, j] = np.arange(len(q))
    peer = np.where(z["helper"], rotate(z["helper"]), rotate(z["guard"]))
    peer[np.arange(len(x)), z["i"]] = z["i"]
    wrong = lookup[q, peer[q, i], peer[q, j]]
    assert (wrong >= 0).all()

    def motion(line):
        peak = line.max(1)
        return stack(
            line, peak * f, peak * near, peak * attack, peak * b, line[:, 0] * f, line[:, 1] * f, peak * ~ray * attack
        )

    ha = face[q, h, a]
    ga = face[q, a, h]
    anchor = np.exp(-norm(loc[q, a] - loc[q, h]) / 600)
    base = stack(common, ha, ga, anchor, anchor * ha, seen[q, h, a], seen[q, a, h])

    # A competing sightline is directional. J may be aiming at another
    # candidate or H may be open to several guards. Exposure assignment
    # control keeps each scored link and both live sets fixed.
    potential = 0.5 * (moving[:, 0, 0] + moving[:, 0, 1])
    danger = (0.15 + 0.85 * f) * near * (0.35 + 0.65 * arm) * np.maximum(ray, 0.75 * potential)
    table = np.zeros((len(x), 10, 10), "f")
    table[q, i, j] = danger
    peers = rotate(z["helper"])

    def support(slot):
        # For an alternate pair, take H's peer but keep its opponent.
        enemy = table[q, :, slot]
        contest = table[q, slot, :]
        without_g = (np.arange(10) != g[:, None]) & z["guard"][q]
        without_h = (np.arange(10) != slot[:, None]) & z["helper"][q]
        other = (enemy * without_g).max(1)
        back = (contest * without_g).max(1)
        alternative = (table[q, g, :] * without_h).max(1)
        joint = (table[q, :, g] * without_h).max(1)
        exposure = other + table[q, a, slot] * (g != a)
        toward = table[q, slot, a]
        return stack(
            other,
            back,
            alternative,
            joint,
            exposure,
            toward,
            exposure * toward,
            danger * other,
            danger * joint,
            danger * alternative,
            (i == g) * exposure,
            (i == h) * exposure,
            (i == g) * alternative,
            (i == h) * alternative,
            (i == g) * joint,
            (i == h) * joint,
        )

    full = stack(base, motion(moving[:, 0]))
    phase = stack(
        z["helper"][q].sum(1) / 4,
        z["guard"][q].sum(1) / 4,
        (z["tick"][q] - z["start"][q]) / 100,
        z["dmg"][q] / 100,
        role == 3,
        role == 2,
        role == 1,
        danger**2,
        danger * (role == 1),
        danger * (role == 2),
        danger * (role == 3),
        (role == 2) * f,
        (role == 3) * f,
        (role == 2) * near,
        (role == 3) * near,
    )
    return dict(
        base=base,
        full=full,
        reverse=stack(base, motion(moving[:, 1])),
        wrong=stack(base, motion(moving[wrong, 0])),
        phase=stack(full, phase),
        context=stack(full, phase, support(h)),
        traded=stack(full, phase, support(peers[q, h])),
    )


def survival(d, z, parts, p, forms):
    """Predict the initially selected helper's death in two seconds.

    Keep the same live player regardless of which first link scores highest.
    Fit outcomes under nine scenarios in training only. Distinguish any
    given role involving the selected helper from that role played by
    someone else. Integrate with held race distributions. Reassignment
    uses a different helper's involvement given the same role probabilities.
    """
    from tidehelp16 import fit_heads

    q, i, j, h, g, role, obs, *_ = parts
    chosen = z["chosen"]
    r = z["r"]
    n = len(r)
    u = np.arange(n)
    partner = rotate(z["helper"])[u, chosen]
    y = (z["death"][u, chosen] <= 128).astype(float)
    x = z["x"][:, -1]

    def package(slot):
        return role + 4 * (h == slot[q])

    def weights(assigned, prob):
        mass = np.bincount(q * 9 + assigned, prob, minlength=9 * n).reshape(n, 9)
        mass[:, 0] = 1 - mass.sum(1)
        return mass

    outcomes = weights(package(chosen), obs)
    # Maximum over each directed set of opponents of the chosen player.
    local = [x[u, chosen, 5], x[u, chosen, 7], z["dmg"], z["helper"].sum(1), z["guard"].sum(1)]
    for loc in (i == chosen[q], j == chosen[q]):
        vmax = np.full((n, forms["full"].shape[1]), -np.inf)
        np.maximum.at(vmax, q[loc], forms["full"][loc])
        local.append(vmax)
    features = np.column_stack(local)
    assert np.isfinite(features).all()
    direct = np.full(n, np.nan)
    branches = np.full((n, 9), np.nan)
    for a, b in partners(d, r, 0, "both", True):
        branches[b] = fit_heads(features, a, b, y[:, None], outcomes, True)[:, :, 0]
        direct[b] = fit_heads(features, a, b, y[:, None], np.column_stack([np.ones(n), np.zeros(n)]), True)[:, 0, 0]
    result = {"direct": direct}
    for name, key, slot in (
        ("full", "full", chosen),
        ("base", "base", chosen),
        ("other", "full", partner),
        ("phase", "phase", chosen),
    ):
        result[name] = (weights(package(slot), p[key][1]) * branches).sum(1)
    rows = []
    for ref, model in (("direct", "full"), ("base", "full"), ("other", "full"), ("direct", "phase")):
        v = result[model]
        new = (v - y) ** 2
        old = (result[ref] - y) ** 2
        rows.append(
            dict(
                section="survival",
                scope="chosen",
                task="death",
                n=n,
                base=old.mean(),
                brier=new.mean(),
                gain=(old - new).mean(),
                ref=ref,
                model=model,
                observed=y.mean(),
                forecast=v.mean(),
                **compare(d.iloc[r], old - new, np.full(n, 1 / n)),
            )
        )
    return rows


def report(d, z, parts, p, forms):
    q, i, j, h, g, role, obs, *_ = parts
    r = z["r"]
    frame = d.iloc[r].reset_index(drop=True)
    n = len(r)
    rows = survival(d, z, parts, p, forms)
    choice = z["cls"]
    known = choice > 0
    u = np.arange(n)
    realized = np.eye(5)[choice]

    def tab(x):
        return np.bincount(q, x, minlength=n)

    def maximum(prob):
        top = np.full(n, -1.0)
        np.maximum.at(top, q, prob)
        where = np.full(n, len(q), int)
        np.minimum.at(where, q, np.where(prob == top[q], np.arange(len(q)), len(q)))
        return where

    def metrics(pred):
        cls, score = pred
        exact = tab((score - obs) ** 2) + (cls[:, 0] - ~known) ** 2
        roleloss = ((cls - realized) ** 2).sum(1)
        owner = maximum(score)
        joint = score / (1 - cls[q, 0])
        # Given the actual role, isolate selection among eligible people.
        correct = role == choice[q]
        aligned = score / cls[q, role]
        pick = maximum(np.where(correct, aligned, 0))
        return dict(
            exact=exact,
            role=roleloss,
            any=(cls[:, 0] - ~known) ** 2,
            guards=(cls[:, 1] - realized[:, 1]) ** 2,
            answer=(cls[:, 3] - realized[:, 3]) ** 2,
            conditional=tab((joint - obs) ** 2),
            named=tab((aligned - obs) ** 2 * correct),
            top=obs[owner],
            assigned=obs[pick],
        )

    losses = {name: metrics(y) for name, y in p.items()}
    first_use = np.zeros(n, bool)
    first_use[first(u >= 0, r, z["tick"])] = True
    for scope, sel in dict(
        all=u >= 0,
        first=first_use,
        multiple=(z["guard"].sum(1) >= 2) & (z["helper"].sum(1) >= 2),
        no_tie=~z["tie"],
        late=known & (z["lag"] >= 32),
        wait=known & (z["lag"] >= 64),
        guard_hits=choice == 1,
        answers=choice == 3,
    ).items():
        rows.append(
            dict(
                section="counts",
                scope=scope,
                n=sel.sum(),
                rounds=len(np.unique(r[sel])),
                ties=z["tie"][sel].sum(),
                **{"class" + str(k): int((choice[sel] == k).sum()) for k in range(5)},
            )
        )
        for task in ("exact", "role", "any", "guards", "answer", "conditional", "named"):
            if scope in ("guard_hits", "answers", "late", "wait") and task not in ("named", "conditional"):
                continue
            if scope != "all" and task not in ("exact", "role", "named", "conditional"):
                continue
            m = sel & known if task in ("named", "conditional") else sel
            w = np.full(m.sum(), 1 / m.sum())
            for ref, name in [
                ("base", "full"),
                ("wrong", "full"),
                ("reverse", "full"),
                ("full", "phase"),
                ("phase", "context"),
                ("traded", "context"),
                ("full", "context"),
                ("second_base", "second_full"),
            ]:
                if scope != "all" and ref not in ("base", "full"):
                    continue
                old = losses[ref][task][m]
                new = losses[name][task][m]
                flag = "assigned" if task == "named" else "top"
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=m.sum(),
                        base=old.mean(),
                        brier=new.mean(),
                        gain=(old - new).mean(),
                        hits=losses[name][flag][m].sum(),
                        old_hits=losses[ref][flag][m].sum(),
                        **compare(frame[m], old - new, w),
                    )
                )
    for name in ("base", "full", "context"):
        cls, pair = p[name]
        for key, select in dict(
            guard=role == 1,
            answer=role == 3,
            either=np.ones(len(q), bool),
            new_guard=(role == 1) & z["opening"],
            new_any=z["opening"],
        ).items():
            best = maximum(np.where(select, pair, -1.0))
            prob = np.where(select[best], pair[best], -1.0)
            for cutoff in (0.15, 0.25, 0.4):
                idx = first(prob >= cutoff, r, z["tick"])
                if len(idx) < 25:
                    continue
                link = best[idx]
                y = obs[link]
                ci = compare(frame.iloc[idx], y - prob[idx], np.full(len(idx), 1 / len(idx)))
                loss = z["death"][idx, j[link]] <= 128
                rows.append(
                    dict(
                        section="alarm",
                        scope=key,
                        model=name,
                        n=len(idx),
                        threshold=cutoff,
                        forecast=prob[idx].mean(),
                        observed=y.mean(),
                        hits=y.sum(),
                        late=(y & (z["lag"][idx] >= 32)).sum(),
                        wait=(y & (z["lag"][idx] >= 64)).sum(),
                        wrong_link=(~y & known[idx]).sum(),
                        none=(~known[idx]).sum(),
                        victim_loss=loss.sum(),
                        hit_loss=(loss & y).sum(),
                        median=np.median(z["lag"][idx][y]) if y.any() else None,
                        bias_low=ci["series_low"],
                        bias_high=ci["series_high"],
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "deltahelp.csv", index=False, float_format="%.9f")
    print(
        df.loc[
            (df.scope == "all") & df.task.isin(["role", "exact", "named"]),
            ["task", "ref", "model", "base", "brier", "gain", "series_low", "series_high", "hits", "old_hits"],
        ]
        .round(6)
        .to_string(index=False)
    )


def train(d, z, parts, forms, seed=167):
    from concurrent.futures import ThreadPoolExecutor

    q, i, j, _, _, role, obs, *_ = parts
    n = len(z["r"])
    width = 6
    count = np.bincount(q)
    index = np.arange(len(q)) - np.repeat(np.cumsum(count) - count, count)
    rank = np.full((n, count.max()), 2.0)
    rank[q, index] = np.where(obs, -1, np.random.default_rng(seed).random(len(q)))
    pick = np.argsort(rank, axis=1)[:, :width]
    valid = pick < count[:, None]
    subset = np.where(valid, pick + (np.cumsum(count) - count)[:, None], 0)
    label = obs[subset] & valid
    assert np.array_equal(label.sum(1), z["cls"] > 0)
    offset = np.where(valid, np.log(np.maximum(1, count / width))[:, None], -np.inf)
    groups = list(partners(d, z["r"], 0, "both", True))

    def one(name):
        x = forms[name]
        w = x.shape[1]
        sample = x[subset] * valid[:, :, None]
        scores = np.full(len(q), np.nan)
        for step, (a, b) in enumerate(groups):
            train = sample[a].reshape(-1, w)
            before = offset[a]
            observed = label[a].reshape(-1).astype("f") @ train
            penalty = 4
            pre = np.linalg.inv(np.linalg.cholesky((train.T @ train).astype(float) * 0.07 + np.eye(w) * penalty)).T
            phi = train @ pre.astype("f")
            target = observed @ pre
            reg = penalty * pre.T @ pre

            def objective(beta, phi=phi, target=target, reg=reg, before=before):
                logits = (phi @ beta.astype("f")).reshape(-1, width) + before
                p = np.exp(logits)
                norm = 1 + p.sum(1)
                rw = reg @ beta
                val = np.log(norm).sum() - target @ beta + 0.5 * beta @ rw
                grad = (p / norm[:, None]).reshape(-1).astype("f") @ phi - target + rw
                return val, grad

            res = minimize(
                objective, np.zeros(w), jac=True, method="L-BFGS-B", options=dict(maxiter=90, ftol=2e-8, gtol=5e-5)
            )
            if abs(res.jac).max() > 0.02:
                dense = train @ pre

                def refine(beta, dense=dense, target=target, reg=reg, before=before):
                    logits = (dense @ beta).reshape(-1, width) + before
                    p = np.exp(logits)
                    norm = 1 + p.sum(1)
                    rw = reg @ beta
                    return np.log(norm).sum() - target @ beta + 0.5 * beta @ rw, (p / norm[:, None]).reshape(
                        -1
                    ) @ dense - target + rw

                res = minimize(refine, res.x, jac=True, method="L-BFGS-B", options=dict(maxiter=60, ftol=1e-11))
            assert abs(res.jac).max() < 0.021, (name, step, res.message, abs(res.jac).max())
            test = b[q]
            scores[test] = x[test] @ (pre @ res.x)
            if step in (0, 9, 49):
                print(name, step, len(groups), res.nit, flush=True)
        p = np.exp(scores)
        den = 1 + np.bincount(q, p)
        p /= den[q]
        cls = np.bincount(q * 5 + role, p, minlength=n * 5).reshape(n, 5)
        cls[:, 0] = 1 / den
        np.testing.assert_allclose(cls.sum(1), 1)
        print(name, ((cls - np.eye(5)[z["cls"]]) ** 2).sum(1).mean(), flush=True)
        return name, (cls, p)

    with ThreadPoolExecutor(max_workers=2) as pool:
        return dict(pool.map(one, forms))


def main():
    d = development()[0]
    z = sample(d)
    z["chosen"] = choose(z)
    parts = labels(z)
    forms = design(d, z, parts)
    p = train(d, z, parts, forms)
    p.update(train(d, z, parts, {"second_" + name: forms[name] for name in ("base", "full")}, seed=168))
    q, i, j = parts[:3]
    edge = np.zeros((len(z["r"]), 10, 10), "f")
    edge[q, i, j] = p["full"][1]
    opening = np.zeros_like(edge, dtype=bool)
    opening[q, i, j] = z["opening"]
    np.savez_compressed(
        OUT / "deltahelp-local.npz",
        **{
            key: z[key]
            for key in (
                "r",
                "tick",
                "i",
                "j",
                "chosen",
                "guard",
                "helper",
                "start",
                "attacker",
                "victim",
                "cls",
                "lag",
                "tie",
                "death",
            )
        },
        **{name: t[0] for name, t in p.items()},
        edge=edge,
        opening=opening,
    )
    report(d, z, parts, p, forms)


if __name__ == "__main__":
    main()
