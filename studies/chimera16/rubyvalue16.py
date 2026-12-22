"""Ruby. Can independent damage form improve the win forecast after a gun kill?

Fixed primary: Orchid Chain vs Form on strict development kills. Net opposing
gun HP dealt minus suffered, in hundreds, relative to expectations from
freeze resources. Track each player in this demo across side changes. Pool
strictly earlier completed rounds with five neutral pseudo-rounds. Contrast
teams and surviving players' deviations from their own team. Add half the
logit change from an independent score and equipment controlled regression.
No frozen history models or held predictions are training inputs.

Each fold fits expected damage on permitted development training rounds.
The prior is the signed sum minus expected, per player. It uses no current
damage, event availability or round status. The kill regression fits a
direct winner model on the legal training kills using Orchid's direct
covariates plus score, clock block and freeze economy. Estimate history
coefficients with one ridge logistic update after projecting out those
controls. Convert back from killer to T perspective. Chain enters at
evaluation only. Reverse negates the held update. Rotate cycles held
survivor identities within side, leaving team terms unchanged. Team fits
the team term alone. Lag excludes the previous round and Side resets
on side switches. Raw omits adjustment for past resources.

Exploratory checks. History uses just the learned history term, Reprice
only its correction to the other covariates, and Flip negates the history
while retaining that correction. Informed omits that correction at resets.
Relative adds killer-oriented score and economy controls. Score adds
side-block net wins and buy differences (last round and averages shrunk
by three additional neutral rounds) to Relative. Joint fits these with
side-block damage form. Joint_increment adds only the change relative to
Score. Joint_team drops the individual component in training, whereas
Side_team only drops it at inference. Freeze independently predicts all
rounds from freeze purchases, cash, clock phase, past score and buys with
or without team form, before any kill. Later means rounds 13 and up.
First_half omits round one. The kill unit gives repeated rounds multiple
votes, so Opening isolates first eligible 5v4 gun kills.

As a separate check, score persistence of form via the next round's
actual net gun damage after resource adjustment. Unit is a player-round
(risk averaged over the ten players) or T-side round-mean. Compare to
zero residual using squared loss and inspect covariance. These probes
use each held outcome once, regardless of how long the round lasts.
Series bootstrap intervals condition on fitted forecasts. Reused
development folds do not provide independent confirmation.
"""

import numpy as np
import pandas as pd
from beechstart16 import roster_history
from cedarflow16 import read as previous
from orchidvalue16 import OUT, design, evaluate, first, fit, intercept, observed, panel, predictors, read
from reefgrid16 import read as roster
from scipy.special import expit, logit
from tidetail16 import intervals


def setup(z):
    h = previous()
    h["ids"] = roster()[h["r"]]
    g = roster_history(h)
    a = g["first"]
    frame = g["frame"].iloc[a].reset_index(drop=True)
    keys = ["series", "demo", "round"]
    row = pd.MultiIndex.from_frame(frame[keys])

    def match(f):
        q = row.get_indexer(pd.MultiIndex.from_frame(f[keys]))
        assert (q >= 0).all()
        return q

    inv = match(z["frame"])
    d = pd.Index(g["r"][a])
    # The index of the first ordinary pause is the round identifier.
    np.testing.assert_array_equal(g["r"][a][inv], z["r"])
    events = np.load(OUT / "popfire-local.npz")["events"]
    r, _, i, j, gun, kind, hp = events.T
    valid = (gun == 1) & (kind == 0) & (hp > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    k = d.get_indexer(r[valid])
    assert (k >= 0).all()
    net = np.zeros((len(a), 10))
    np.add.at(net, (k, i[valid]), hp[valid] / 100)
    np.add.at(net, (k, j[valid]), -hp[valid] / 100)
    np.testing.assert_allclose(net.sum(1), 0, atol=1e-10)
    gear = g["gear0"] / 5000
    own = gear.reshape(-1, 2, 5).mean(2)
    ally = own.repeat(5, axis=1)
    other = np.roll(ally, 5, axis=1)
    side = np.broadcast_to(g["sign"], gear.shape)
    basis = np.stack(
        [
            np.ones_like(gear),
            side,
            gear,
            gear**2,
            ally,
            other,
            ally * other,
            gear * other,
            g["premium"],
            g["freeze"][:, :, 12],
        ],
        axis=2,
    )
    rd = g["rr"]
    money = g["cash"].reshape(-1, 2, 5).mean(2) / 5000
    score = g["lead"][a]
    age = np.c_[score, score / (rd + 3), rd, rd > 12, g["critical"][a], np.isin(rd, [1, 13]), own, money]
    roles = np.stack([net, *basis.transpose(2, 0, 1)], axis=2)
    lagged = {}
    u, v, same, gap, *_ = g["log"]
    # Already decided rounds only, from freeze buy and final outcome.
    # Group by current side block to expose the implicit score adjustment.
    outcomes = 2 * g["y"][a] - 1
    buys = own[:, 0] - own[:, 1]
    values = np.c_[outcomes, buys]
    block = np.zeros((len(rd), 4))
    for col, sel in enumerate([same, same & (gap == 1)]):
        np.add.at(block[:, col * 2 : col * 2 + 2], u[sel], values[v[sel]])
    block[:, :2] /= 3 + np.bincount(u[same], minlength=len(rd))[:, None]
    contextual = z["sign"][:, None] * block[inv]
    slots = np.arange(10)
    prev = np.where(g["orient"][u, v, None] == 1, slots, (slots + 5) % 10)
    ids = h["ids"][a]
    np.testing.assert_array_equal(ids[u], ids[v[:, None], prev])
    for name, sel in [("form", gap > 0), ("lag", gap > 1), ("side", same), ("side_lag", same & (gap > 1))]:
        total = np.zeros_like(roles)
        np.add.at(total, u[sel], roles[v[sel, None], prev[sel]])
        n = np.bincount(u[sel], minlength=len(a))
        lagged[name] = total / (n[:, None, None] + 5)
    # Recompute full history by emitting the forecast before each update.
    for code in np.unique(g["code"]):
        members = np.flatnonzero(g["code"] == code)
        prior = np.zeros_like(roles[0])
        for t, k in enumerate(members[np.argsort(rd[members])]):
            assert rd[k] == t + 1
            np.testing.assert_allclose(lagged["form"][k], prior[ids[k]] / (5 + t), atol=1e-9)
            prior[ids[k]] += roles[k]
    freeze = np.c_[age, block, own[:, 0] - own[:, 1], (own[:, 0] - own[:, 1]) ** 2, gear.reshape(-1, 2, 5).std(2)]
    return (
        frame,
        inv,
        net,
        basis,
        age[inv],
        contextual,
        lagged,
        freeze,
        {s: (x[:, a], y[:, a]) for s, (x, y) in h["flags"].items()},
    )


def features(z, inv, val):
    pos = val[inv].reshape(-1, 2, 5)
    mean = pos.mean(2)
    living = (z["x"][:, 1, :, 5] > 0).reshape(-1, 2, 5)
    personal = ((pos - mean[:, :, None]) * living).sum(2) / living.sum(2).clip(1)
    team = mean[:, 0] - mean[:, 1]
    individual = personal[:, 0] - personal[:, 1]
    return z["sign"][:, None] * np.c_[team, individual]


def partial(t, use, h, lhs, w, residual):
    scale = t[use].std(0).clip(0.05)
    d = t[use] / scale
    coeff = np.linalg.solve(lhs, h.T @ (w[:, None] * d))
    f = d - h @ coeff
    price = np.linalg.solve(f.T @ (w[:, None] * f) + np.eye(f.shape[1]) * 500, f.T @ residual)
    return scale, coeff, price


def basefit(control, use, won):
    m = intercept(design(control, use))
    h = m[use]
    beta = fit(h, won[use], 180)
    prob = expit(h @ beta)
    w = prob * (1 - prob)
    reg = np.eye(h.shape[1]) * 180
    reg[0, 0] = 0
    lhs = h.T @ (w[:, None] * h) + reg
    return m, h, beta, prob, w, lhs


def refit(s, z, x, ix, bank, data, rows):
    frame, inv, net, basis, age, contextual, lagged, freeze, flags = data
    opening = {k: np.full(len(frame), np.nan) for k in ("known", "side", "form")}
    ids = flags[s][1].any(0)
    risk = np.full_like(net, np.nan)
    prior = np.full_like(net, np.nan)
    active = z["active"]
    assert np.array_equal(ix, np.flatnonzero(active & ids[inv]))
    names = [
        "form",
        "team",
        "rotate",
        "lag",
        "side",
        "raw",
        "history",
        "reprice",
        "flip",
        "side_history",
        "side_reprice",
        "side_rotate",
        "side_flip",
        "side_team",
    ]
    prices = []
    tilt = {k: np.zeros(len(ix)) for k in names}
    count = np.zeros(len(ix))
    base = np.zeros(len(ix))
    won = np.where(z["sign"] > 0, z["frame"].win, 1 - z["frame"].win)
    control = np.c_[x, age]
    # Stronger control diagnostic with the score and means relative to killer.
    role = z["sign"][:, None] * age[:, [0, 1, 6, 8]]
    role[:, 2:] -= z["sign"][:, None] * age[:, [7, 9]]
    oriented = np.c_[x, age, role]
    tilt["relative"] = np.zeros(len(ix))
    tilt["relative_side"] = np.zeros(len(ix))
    for k in ("score", "joint", "joint_team", "joint_rotate", "joint_increment", "joint_lag"):
        tilt[k] = np.zeros(len(ix))
    for train, test in zip(*flags[s], strict=True):
        assert not set(frame.series[train]) & set(frame.series[test])
        a = basis[train].reshape(-1, basis.shape[2])
        b = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * 5, a.T @ net[train].ravel())
        val = {name: v @ np.r_[1, -b] for name, v in lagged.items()}
        val["raw"] = lagged["form"][..., 0]
        val["rotate"] = np.roll(val["form"].reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)
        prior[test] = val["form"][test]
        risk[test] = net[test] - basis[test] @ b
        for key in opening:
            mat = freeze
            if key != "known":
                strength = val[key][:, :5].mean(1) - val[key][:, 5:].mean(1)
                mat = np.c_[mat, strength]
            mat = intercept(design(mat, train))
            beta = fit(mat[train], frame.win.to_numpy(float)[train], 40)
            opening[key][test] = expit(mat[test] @ beta)
        use = train[inv] & active
        keep = test[inv[ix]]
        if not keep.any():
            continue
        count[keep] += 1
        v = ix[keep]
        m, h, beta, prob, w, lhs = basefit(control, use, won)
        base[keep] = z["sign"][v] * (m[v] @ beta)
        for key in ("form", "team", "side", "lag", "raw"):
            t = features(z, inv, val["form" if key == "team" else key])
            if key == "team":
                t = t[:, :1]
            scale, coeff, price = partial(t, use, h, lhs, w, won[use] - prob)
            for name in [key, "rotate"] if key == "form" else [key]:
                pred = t if name == key else features(z, inv, val[name])
                delta = (pred[v] / scale - m[v] @ coeff) @ price
                tilt[name][keep] = z["sign"][v] * delta
            if key in ("form", "side"):
                prefix = "side_" if key == "side" else ""
                history = z["sign"][v] * (t[v] / scale @ price)
                residual = tilt[key][keep] - history
                tilt[prefix + "history"][keep] = history
                tilt[prefix + "reprice"][keep] = residual
                tilt[prefix + "flip"][keep] = residual - history
                if key == "side":
                    peer = np.roll(val["side"].reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10)
                    tilt["side_rotate"][keep] = residual + z["sign"][v] * (features(z, inv, peer)[v] / scale @ price)
                    tilt["side_team"][keep] = residual + z["sign"][v] * (t[v, 0] / scale[0] * price[0])
                prices.append((key, *price))
        # Refit adjusting explicitly for killer-relative score and resource differences.
        m, h, _, prob, w, lhs = basefit(oriented, use, won)
        for key, name in [("form", "relative"), ("side", "relative_side")]:
            t = features(z, inv, val[key])
            scale, coeff, price = partial(t, use, h, lhs, w, won[use] - prob)
            tilt[name][keep] = z["sign"][v] * ((t[v] / scale - m[v] @ coeff) @ price)
        # Compare updating only from side score and buy, vs jointly
        # estimating both those terms and net HP on the same direct fit.
        vform = features(z, inv, val["side"])
        side_lag = features(z, inv, val["side_lag"])
        rotated = features(z, inv, np.roll(val["side"].reshape(-1, 2, 5), 1, axis=2).reshape(-1, 10))
        for key, t in [
            ("score", contextual),
            ("joint", np.c_[contextual, vform]),
            ("joint_team", np.c_[contextual, vform[:, 0]]),
            ("joint_lag", np.c_[contextual, side_lag]),
        ]:
            scale, coeff, price = partial(t, use, h, lhs, w, won[use] - prob)

            def shift(values, scale=scale, coeff=coeff, price=price, m=m, v=v):
                return z["sign"][v] * ((values[v] / scale - m[v] @ coeff) @ price)

            tilt[key][keep] = shift(t)
            if key == "joint":
                tilt["joint_rotate"][keep] = shift(np.c_[contextual, rotated])
        tilt["joint_increment"][keep] = tilt["joint"][keep] - tilt["score"][keep]
    np.testing.assert_array_equal(count, 1)
    print(s, "mean team, survivor coefficients", pd.DataFrame(prices).groupby(0).mean())
    rd = z["frame"]["round"].to_numpy()[ix]
    tilt["informed"] = np.where(rd > 1, tilt["form"], 0)
    tilt["side_informed"] = np.where((rd > 1) & (rd != 13) & ~((rd >= 25) & ((rd - 25) % 3 == 0)), tilt["side"], 0)
    tilt["reverse"] = -tilt["form"]
    p = logit(bank["chain"])
    out = {k: expit(p + 0.5 * v) for k, v in tilt.items()}
    out.update(chain=bank["chain"], direct=expit(base), extended=expit(base + tilt["form"]))
    for scope, subset in [
        ("all", ids),
        ("first_half", ids & frame["round"].between(2, 12).to_numpy()),
        ("later", ids & (frame["round"].to_numpy() > 12)),
    ]:
        if s != "strict" and scope != "all":
            continue
        part = frame[subset].reset_index(drop=True)
        assert all(np.isfinite(v[subset]).all() for v in opening.values())
        evaluate(
            rows,
            s,
            "freeze",
            scope,
            part,
            part.win.to_numpy(float),
            {k: v[subset] for k, v in opening.items()},
            [("known", "form"), ("known", "side")],
            np.ones(len(part)),
        )
    return out, frame[ids].reset_index(drop=True), risk[ids], prior[ids]


def stability(rows, s, frame, target, prior):
    for name, k in [
        ("all", frame["round"] > 1),
        ("first_half", frame["round"].between(2, 12)),
        ("later", frame["round"] > 12),
    ]:
        panel = frame[k].reset_index(drop=True)
        x, y = prior[k], target[k]

        def center(v):
            return v - v.reshape(-1, 2, 5).mean(2).repeat(5, 1)

        def team(v):
            return (v[:, :5] - v[:, 5:]).mean(1, keepdims=True) / 2

        for unit, u, v in [("side", team(x), team(y)), ("individual", center(x), center(y))]:
            err = (v**2 - (v - u) ** 2).mean(1)
            cov = (u * v).mean(1)
            ci = intervals(panel, np.ones(len(err)), np.c_[err, cov])
            rows.append(
                dict(
                    split=s,
                    policy="round",
                    task="damage",
                    scope=name,
                    ref="zero",
                    model=unit,
                    n=len(u),
                    base=np.mean(v**2),
                    score=np.mean((v - u) ** 2),
                    gain=err.mean(),
                    low=ci["series_low"][0],
                    high=ci["series_high"][0],
                    cov=cov.mean(),
                    cov_low=ci["series_low"][1],
                    cov_high=ci["series_high"][1],
                    slope=cov.mean() / np.mean(u**2),
                )
            )


def main():
    z = read()
    raw, x = predictors(z)
    data = setup(z)
    obs, loss, shot = observed(z)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank, _ = panel(z, obs, loss, shot, raw, x, s)
        result, f, y, p = refit(s, z, x, ix, bank, data, rows)
        stability(rows, s, f, y, p)
        head = first(z["r"][ix], z["tick"][ix], -ix)
        opening = head[(z["left"][ix[head]] == 5) & (z["right"][ix[head]] == 4)]
        rd = z["frame"]["round"].to_numpy()[ix]
        scopes = dict(
            all=np.arange(len(ix)),
            opening=opening,
            first_half=np.flatnonzero((rd > 1) & (rd <= 12)),
            later=np.flatnonzero(rd > 12),
        )
        for name, idx in scopes.items():
            f = z["frame"].iloc[ix[idx]].reset_index(drop=True)
            tests = [("chain", "form")]
            if name in ["all", "opening"]:
                tests.extend((k, "form") for k in ["team", "rotate", "lag", "side", "reverse", "raw"])
                tests.append(("direct", "extended"))
                tests.extend(
                    ("chain", k)
                    for k in (
                        "informed",
                        "side",
                        "side_informed",
                        "history",
                        "reprice",
                        "side_history",
                        "side_reprice",
                        "relative",
                        "relative_side",
                    )
                )
                tests.extend((k, "form") for k in ("flip", "reprice"))
                tests.extend((k, "side") for k in ("side_rotate", "side_flip", "side_team", "side_reprice"))
                tests.extend(
                    [
                        ("chain", "score"),
                        ("chain", "joint"),
                        ("chain", "joint_increment"),
                        ("score", "joint"),
                        ("joint_team", "joint"),
                        ("joint_rotate", "joint"),
                        ("joint_lag", "joint"),
                    ]
                )
                if s != "strict":
                    tests = [
                        p
                        for p in tests
                        if p[0] in ("chain", "joint_rotate", "rotate", "score")
                        and p[1] in ("form", "side", "joint_increment", "joint")
                    ]
            n = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                name,
                f,
                f.win.to_numpy(float),
                {k: v[idx] for k, v in result.items()},
                tests,
                np.ones(len(f)),
            )
            print(s, name, *(round(rows[n][k], 8) for k in ["base", "score", "gain", "low", "high"]), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "rubyvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
