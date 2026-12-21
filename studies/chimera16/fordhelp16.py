"""Does forecasting the eight surrounding players help beyond the injury pair?

Held development injury clocks, excluding both teams, event and map from
each fit. A shoots V. Use the unchanged deltahelp support role forecasts
and held estuarynet mechanical two-second death probabilities at step 224.
No GPU work here. Train the converged split payoff on actual support roles
and casualty indicators in the legal training fold. Predict all combinations
of ten death flags and five supporting roles. Never plug held outcomes into
forecasts. Independent probabilities give some mass to implausible branch
combinations. Already dead players have zero probability of dying again.

Pair exactly checks the prior two-person estuarylink estimate. Count and
full retain the two-player branch terms, refit with all surrounding deaths
and re-estimate all coefficients. Count pools these losses by side. Full
also allows the price to depend on identity-specific resources and current
coverage. Rotate risks only within nonfocal living teammates at fixed count
distribution. Other controls replace nonfocal risks only. Hybrid restores
the non-GPU victim marginal in the all-player model. All round forecasts
are for V's side. No causal or perception claims.

Begin models train the payoff on only the first eligible injury per
round. They retain the same held risk forecasts and training-only prior
from the ordinary clocks. An away control replaces only the other living
players' probabilities. Instant and later split total probability at
32 ticks using the late head capped at total mortality. Uniform assigns
each surrounding teammate the same side mean risk. Rotated shuffles the
risk estimates, while away_rotate recomputes them from rotated headings.
Survival transports the earlier two-player dependence, coupled also
retains the earlier role dependence, fixing all held marginal risks.
The primary scores weight series, rounds and eligible clocks equally
within their parent group. Uncertainty resamples fixed series scores.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from deltavalue16 import context
from estuaryvalue16 import standard, variants
from exactbridge16 import partners
from gapfresh16 import rotate
from history16 import OUT, development
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from reefhelp16 import flash
from scipy.optimize import minimize
from scipy.special import expit


def archive(z, name):
    f = np.load(OUT / (name + "-local.npz"))
    for key in ("r", "tick"):
        np.testing.assert_array_equal(f[key], z[key])
    return f


def load(z):
    with archive(z, "deltahelp") as f:
        for key in ("i", "j", "chosen"):
            np.testing.assert_array_equal(f[key], z[key])
        role = f["cls"]
        probs = f["full"]
    with archive(z, "estuarylink") as f:
        scores = {k: f[k] for k in ("original", "split", "pooled", "mechanics224", "shooter", "blend")}
    nets = {}
    for k in ("mechanics", "joint", "blank", "solo", "rotate", "peer", "family"):
        with archive(z, "estuarynet-strict-" + k) as f:
            nets[k] = f["player224"][:, :, 0].astype(float) * z["live"]
            if k == "mechanics":
                z["late"] = f["player224"][:, :, 3].astype(float) * z["live"]
                nets["step96"] = f["player96"][:, :, 0].astype(float) * z["live"]
                scores["gpu"] = np.where(z["j"] < 5, f["win224"], 1 - f["win224"]).astype(float)
    with archive(z, "deltarisk-strict") as f:
        nets["linear"] = f["cover"][:, :, 0].astype(float) * z["live"]
    with archive(z, "estuaryhelp") as f:
        prior = f["p_coupled"].sum(1)
        z["victim_prior"] = prior[:, 2] + prior[:, 3]
    return scores, role, probs, nets


def away(z):
    live = z["live"]
    slots = np.arange(10)[None]
    other = (slots != z["i"][:, None]) & (slots != z["j"][:, None])
    mask = live & other
    z["others"] = mask
    z["index"] = np.where(other)[1].reshape(-1, 8)
    sign = np.where(slots < 5, -1, 1)
    x = z["x"][:, -1]
    count = live.reshape(-1, 2, 5).sum(2)[:, slots[0] // 5]
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000

    def centered(t):
        avg = (t * mask).reshape(-1, 2, 5).sum(2) / mask.reshape(-1, 2, 5).sum(2).clip(min=1)
        return t - avg[:, slots[0] // 5]

    u = np.arange(len(x))
    actor = z["i"]
    close = np.exp(-np.linalg.norm(x[:, :, :3] - x[u, actor, None, :3], axis=-1) / 750)
    line = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    target = np.exp(-degrees(x) / 19)
    seen = np.maximum(line, 0.7 * z["line"][:, :2].mean(1))
    pressure = (target * seen).max(2)
    threatened = (target * seen).max(1)
    chosen = slots == z["chosen"][:, None]
    terms = [
        3 * sign,
        sign * (count <= 2),
        sign * 4 / count,
        1,
        sign * 2 * centered(hp),
        sign * 2 * centered(gear),
        sign * centered(close),
        sign * centered(chosen),
        sign * centered(pressure),
        sign * centered(threatened),
    ]
    return mask[:, :, None] * np.stack(np.broadcast_arrays(*terms), axis=2)


def surfaces(d, z, role, prior_inputs, pool, first_fit=False):
    raw, here, geo, vital, _ = prior_inputs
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
    terms = away(z)
    actual = np.c_[sign[:, None] * costs[role, fate], (terms * dead[:, :, None]).sum(1)]
    modes = dict(pair=0, count=4, full=terms.shape[-1])
    selected = np.ones(n, bool)
    if first_fit:
        selected[:] = False
        selected[first(r >= 0, r, z["tick"])] = True
        modes = dict(direct=-costs.shape[-1], pair=0, full=terms.shape[-1])
    out = {name: (np.full((n, 5, 4), np.nan), np.zeros((n, 10))) for name in modes}
    for step, (aa, bb) in enumerate(partners(d, np.arange(len(d)), 0, "both", True)):
        a, b = aa[r] & selected, bb[r]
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
        for name, k in modes.items():
            size = end + k
            xtr = np.ascontiguousarray(train[:, :size])
            origin = np.zeros(size)
            origin[: len(beta)] = beta
            reg = np.full(size, 140.0)
            reg[0] = 0
            pre = np.linalg.inv(np.linalg.cholesky(fisher[:size, :size])).T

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
            start = sign[b] * (eta[b] + x[b] @ delta[:width])
            if name == "direct":
                out[name][0][b] = start[:, None, None]
                continue
            out[name][0][b] = start[:, None, None] + (costs @ delta[width:end])[None]
            if k:
                out[name][1][b] = sign[b, None] * (terms[b, :, :k] @ delta[end:])
        if step % 20 == 0:
            print("fit", step, flush=True)
    return out


def timing(d, z, nets):
    """Hold legal-fold priors by relation, side, roster size and V status.

    P(early) = max(0, death - late). Late risk is then conditional on
    no early death. Early-only and late-only replace one component of
    this prior. The win model only sees total two-second risks.
    The heads are jointly learned. This decomposition does not identify
    when the player received a signal or separate independent causes.
    """
    mask = z["others"]
    i, j = np.where(mask)
    count = mask.reshape(len(mask), 2, 5).sum(2)
    side = j // 5
    active = z["live"][i, z["j"][i]]
    key = (((count[i, side] - 1) * 4 + count[i, 1 - side] - 1) * 2 + side) * 4 + 2 * z["ours"][i, j] + active
    dead = z["died"][i, j]
    base = np.full((len(i), 2), np.nan)
    for tr, te in partners(d, z["r"], 0, "both", True):
        t = tr[i]
        b = te[i]
        denom = np.bincount(key[t], minlength=128)
        for col, y in enumerate((dead < 32, (dead >= 32) & (dead <= 128))):
            num = np.bincount(key[t], weights=y[t], minlength=128)
            rate = (num + 25 * y[t].mean()) / (denom + 25)
            base[b, col] = rate[key[b]]
    assert np.isfinite(base).all()
    p = nets["mechanics"][mask]
    late = z["late"][mask]
    early = np.maximum(0, p - late)
    deferred = (p - early) / (1 - early).clip(min=1e-12)
    early0 = base[:, 0]
    late0 = base[:, 1] / (1 - early0)

    def merge(e, l):
        out = nets["mechanics"].copy()
        out[mask] = e + (1 - e) * l
        return out

    net = nets["mechanics"]
    np.testing.assert_allclose(merge(early, deferred), net)
    avg = (net * mask).reshape(len(mask), 2, 5).sum(2) / count
    same = net.copy()
    same[mask] = avg[i, side]
    priors = merge(early0, late0)
    return dict(
        prior=priors,
        instant=merge(early, late0),
        later=merge(early0, deferred),
        uniform=same,
        helpers=np.where(z["ours"], net, priors),
        guards=np.where(z["ours"], priors, net),
    )


def balance(z, p):
    """Forecast victim-side casualty deficit from ten marginal risks."""
    t = mass(p[:, :5])
    c = mass(p[:, 5:])
    count = np.unpackbits(np.arange(32, dtype="uint8")[:, None], axis=1).sum(1)
    worse = count[:, None] > count[None]
    ct = np.einsum("ni,ij,nj->n", c, worse, t)
    tt = np.einsum("ni,ij,nj->n", t, worse, c)
    return np.where(z["j"] < 5, tt, ct)


def report(d, z, nets, away, scores):
    r = z["r"]
    y = d.win.to_numpy()[r] == (z["j"] < 5)
    u = np.arange(len(r))
    live = z["live"]
    mask = z["others"]
    count = live.reshape(len(r), 2, 5).sum(2)
    fair = count[:, 0] == count[:, 1]
    active = live[u, z["j"]]
    firstcase = first(r >= 0, r, z["tick"])
    key = [
        "prior",
        "instant",
        "later",
        "helpers",
        "guards",
        "linear",
        "rotate",
        "solo",
        "uniform",
        "rotated",
        "blank",
        "peer",
        "joint",
        "family",
    ]
    controls = {k: away[k] for k in key}
    controls["full"] = nets["mechanics"]
    dead = z["died"] <= 128
    deficit = (dead * np.where(z["ours"], 1, -1)).sum(1) > 0
    risk = {k: (((v - dead) ** 2) * mask).sum(1) / mask.sum(1) for k, v in controls.items()}
    role = {k: balance(z, v) for k, v in controls.items()}
    np.testing.assert_allclose(role["rotated"], role["full"])
    np.testing.assert_allclose(role["full"], z["deficit_same"], atol=1e-9)
    role["coupled"] = z["deficit_joint"]
    wins = {k: (v - y) ** 2 for k, v in scores.items()}
    comparisons = [
        ("full", "coupled"),
        ("full", "survival"),
        ("survival", "coupled"),
        ("pair", "full"),
        ("count", "full"),
        ("pair", "count"),
        ("rotated", "full"),
        ("rotated_guards", "full"),
        ("rotated_helpers", "full"),
        ("full", "hybrid"),
        ("shooter", "hybrid"),
        ("blend", "hybrid"),
        ("split", "full"),
        ("original", "full"),
        ("pooled", "full"),
        ("gpu", "full"),
        ("split", "hybrid"),
        ("original", "hybrid"),
        ("away_prior", "away_instant"),
        ("away_prior", "away_later"),
        ("away_prior", "away_helpers"),
        ("away_prior", "away_guards"),
    ]
    comparisons.extend([(k, "full") for k in scores if k.startswith(("away_", "all_", "pair_"))])
    rows = []
    for scope, take in dict(
        all=u,
        first=firstcase,
        live=u[active],
        fatal=u[~active],
        even=u[fair],
        ten=u[live.sum(1) == 10],
        first_ten=firstcase[live[firstcase].sum(1) == 10],
        later=np.setdiff1d(u, firstcase),
    ).items():
        frame = d.iloc[r[take]]
        w = weights(frame)

        def save(task, ref, key, loss, forecast=None, target=None, take=take, w=w, frame=frame, scope=scope):
            old = loss[ref][take]
            new = loss[key][take]
            ci = compare(frame, old - new, w)
            columns = {}
            if forecast is not None:
                columns.update(
                    predicted=w @ forecast[key][take],
                    observed=w @ target[take],
                    mean_shift=w @ np.abs(forecast[key][take] - forecast[ref][take]),
                )
            rows.append(
                dict(
                    scope=scope,
                    task=task,
                    n=len(take),
                    ref=ref,
                    model=key,
                    base=w @ old,
                    brier=w @ new,
                    gain=w @ (old - new),
                    **columns,
                    **ci,
                )
            )

        if scope == "first":
            for ref, name in [
                ("begin_direct", "begin_full"),
                ("begin_pair", "begin_full"),
                ("begin_prior", "begin_full"),
                ("full", "begin_full"),
                ("hybrid", "begin_hybrid"),
                ("split", "begin_direct"),
                ("split", "begin_full"),
            ]:
                save("win", ref, name, wins, scores, y)
        for ref, name in comparisons:
            if scope not in ("all", "first") and (
                ref
                not in ("pair", "split", "shooter", "away_prior", "away_solo", "away_later", "away_instant", "rotated")
                or name not in ("full", "hybrid")
            ):
                continue
            save("win", ref, name, wins, scores, y)
        if scope in ("all", "first"):
            costs = {k: (p - deficit) ** 2 for k, p in role.items()}
            save("deficit", "full", "coupled", costs, role, deficit)
            for ref in key:
                save("other_death", ref, "full", risk)
                save("deficit", ref, "full", costs, role, deficit)
        rows.append(
            dict(
                scope=scope,
                task="coverage",
                n=len(take),
                series_n=frame.series.nunique(),
                rounds=len(np.unique(r[take])),
                living=mask[take].sum(),
                deaths=(dead & mask)[take].sum(),
                clipped=((nets["mechanics"] < z["late"]) & mask)[take].sum(),
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "fordhelp.csv", index=False, float_format="%.9f")
    print(
        frame.loc[
            frame.scope.isin(["all", "first"])
            & frame.task.eq("win")
            & frame.ref.isin(
                [
                    "pair",
                    "count",
                    "shooter",
                    "split",
                    "rotated",
                    "away_prior",
                    "away_instant",
                    "away_later",
                    "away_guards",
                    "away_helpers",
                    "away_solo",
                ]
            ),
            ["scope", "ref", "model", "base", "brier", "gain", "series_low", "series_high"],
        ]
        .round(6)
        .to_string(index=False)
    )


def role_mass(z, role, p, hybrid=False):
    u = np.arange(len(p))
    pa = p[u, z["i"]]
    pv = z["victim_prior"] if hybrid else p[u, z["j"]]
    return role[:, :, None] * np.c_[(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv][:, None]


def mass(p):
    v = np.ones((len(p), 1))
    for t in p.T:
        v = np.c_[v * (1 - t[:, None]), v * t[:, None]]
    return v


def coupled(z, role, p):
    """Transport support/focal interaction only at fixed held marginals.

    Rake the estuaryhelp joint forecasts to the two GPU death risks and
    the deltahelp race probabilities. Maintain impossible repeated death
    for V at zero. No held event outcomes enter this operation.
    """
    with archive(z, "estuaryhelp") as f:
        w = f["p_coupled"].astype(float)
    u = np.arange(len(p))
    pa = p[u, z["i"]]
    pv = p[u, z["j"]]

    def marginal(table, flag):
        return (table * flag[None, None, :]).sum((1, 2))

    ia = np.arange(4) % 2 == 1
    iv = np.arange(4) >= 2
    for _ in range(200):
        for flag, rate in [(ia, pa), (iv, pv)]:
            mass = marginal(w, flag)
            scale = np.where(
                flag[None, :],
                (rate / mass.clip(min=1e-16))[:, None],
                ((1 - rate) / (1 - mass).clip(min=1e-16))[:, None],
            )
            w *= scale[:, None, :]
        w *= (role / w.sum(2))[:, :, None]
        delta = max(abs(marginal(w, ia) - pa).max(), abs(marginal(w, iv) - pv).max())
        if delta < 1e-8:
            break
    assert delta < 1e-7, delta
    np.testing.assert_allclose(w.sum(2), role)
    return w


def integrate(d, z, role, nets, surface, scores):
    p = nets["mechanics"]
    n = len(p)
    u = np.arange(n)
    idx = z["index"]
    outside = z["others"]
    peer = rotate(outside)
    rotated = np.take_along_axis(p, peer, axis=1)

    def swap(x, mask=outside):
        return np.where(mask, x, p)

    away = {name: swap(q) for name, q in nets.items() if name != "mechanics"}
    away.update(timing(d, z, nets))
    away["rotated"] = swap(rotated)
    for side, mask in [("helpers", z["ours"]), ("guards", ~z["ours"])]:
        away["rotated_" + side] = swap(rotated, outside & mask)
    np.testing.assert_allclose(np.sort(away["rotated"].reshape(n, 2, 5), 2), np.sort(p.reshape(n, 2, 5), 2))
    grid = (np.arange(256)[:, None] >> np.arange(8)) & 1
    table = role_mass(z, role, p)
    alt = role_mass(z, role, p, True)
    joint = coupled(z, role, p)
    pair_only = role[:, :, None] * joint.sum(1)[:, None, :]
    z["deficit_joint"] = np.zeros(n)
    z["deficit_same"] = np.zeros(n)
    scores["pair"] = (expit(surface["pair"][0]) * table).sum((1, 2))
    np.testing.assert_allclose(scores["pair"], scores["mechanics224"], atol=1e-7)
    np.testing.assert_allclose((expit(surface["pair"][0]) * alt).sum((1, 2)), scores["shooter"], atol=1e-7)
    scores["begin_direct"] = expit(surface["begin_direct"][0][:, 0, 0])
    scores["begin_pair"] = (expit(surface["begin_pair"][0]) * table).sum((1, 2))

    def save(name, b, x):
        scores.setdefault(name, np.full(n, np.nan))[b] = x

    for b in np.array_split(u, 32):
        ind = idx[b]

        def reduce(risk, b=b, ind=ind):
            return mass(risk[b[:, None], ind])

        probs = reduce(p)
        for name in ("count", "full", "begin_full"):
            const, cost = surface[name]
            burden = cost[b[:, None], ind] @ grid.T
            # Original pair states, supporting event, surrounding roster.
            v = expit(const[b, :, :, None] + burden[:, None, None, :])
            local = np.einsum("ijk,ijkl->il", table[b], v)
            value = (local * probs).sum(1)
            save(name, b, value)
            if name == "count":
                np.testing.assert_allclose((local * reduce(away["rotated"])).sum(1), value, atol=1e-9)
                continue
            hybrid = np.einsum("ijk,ijkl->il", alt[b], v)
            if name == "begin_full":
                save("begin_hybrid", b, (hybrid * probs).sum(1))
                save("begin_prior", b, (local * reduce(away["prior"])).sum(1))
                continue
            save("hybrid", b, (hybrid * probs).sum(1))
            for variant, posterior in [("coupled", joint), ("survival", pair_only)]:
                save(variant, b, np.einsum("ijk,ijkl,il->i", posterior[b], v, probs))
            gap = np.where(z["ours"][b[:, None], ind], 1, -1) @ grid.T
            exceed = gap[:, None, :] + np.array([0, -1, 1, 0])[None, :, None] > 0
            for title, prob in [("joint", joint), ("same", table)]:
                z["deficit_" + title][b] = np.einsum("ij,ijl,il->i", prob[b].sum(1), exceed, probs)
            for key, q in away.items():
                title = key if key.startswith("rotated") else "away_" + key
                save(title, b, (local * reduce(q)).sum(1))
            for key in ("solo", "rotate", "joint", "linear"):
                w = nets[key]
                changed = role_mass(z, role, w)[b]
                save("all_" + key, b, np.einsum("ijk,ijkl,il->i", changed, v, reduce(w)))
                save("pair_" + key, b, np.einsum("ijk,ijkl,il->i", changed, v, probs))
    assert all(np.isfinite(v).all() for v in scores.values())
    return away


def main():
    d, h = development()[:2]
    z = read()
    scores, role, probs, nets = load(z)
    inputs = context(d, h, z)
    pool, _ = variants(z)
    surface = surfaces(d, z, role, inputs, pool)
    begin = surfaces(d, z, role, inputs, pool, True)
    surface.update({"begin_" + k: v for k, v in begin.items()})
    away = integrate(d, z, probs, nets, surface, scores)
    np.savez_compressed(
        OUT / "fordhelp-local.npz",
        r=z["r"],
        tick=z["tick"],
        **scores,
        offset=surface["full"][0],
        effect=surface["full"][1],
    )
    report(d, z, nets, away, scores)


if __name__ == "__main__":
    main()
