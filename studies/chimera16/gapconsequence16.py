"""Forecast a kill between two living players with a projected opening.

Classes are neither, T kills CT, CT kills T. Score a second outcome that
requires no swift trade. Train both directly or estimate a conditional
trade probability for each hypothetical victim and marginalize. No actual
victim identity is used at inference. All demos here are development data.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplanehold16 import paths, transfer
from gaplanes16 import calls
from gaplanesmoke16 import design
from gappairside16 import directional
from gapreadyfirst16 import readiness
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def labels(r, i, j, live):
    """Three-second pair kill. The next two seconds fit in the five-second cache.

    Require live killer and live responder through their respective kill
    ticks. An earlier round end precludes further responses. Any cause counts.
    """
    with np.load(OUT / "outcomes-local.npz") as data:
        delay = data["when"][r]
        who = data["who"][r]
    when = np.where(delay > 0, delay, 321)
    assert (live[r, i] & live[r, j]).all()
    ix = np.arange(len(r))[:, None]
    attacker = np.c_[i, j]
    victim = attacker[:, ::-1]
    time = when[ix, victim]
    death = when[ix, attacker]
    kill = (time <= 192) & (who[ix, victim] == attacker) & (time < death)
    third = who[ix, attacker]
    peer = np.maximum(third, 0)
    trade = (
        kill
        & (death - time <= 128)
        & (third >= 0)
        & (third != victim)
        & (third // 5 == victim // 5)
        & live[r[:, None], peer]
        & (when[ix, peer] > death)
    )
    assert (kill.sum(1) <= 1).all() and not (trade & ~kill).any()
    y = kill @ np.array([1, 2])
    lead = np.where(kill, time, 321).min(1)
    return y, trade.any(1), lead


def support(h, r, i, j):
    """Model allies of either endpoint against the same opponent at cutoff."""
    x = h[r, -1]
    live = x[:, :, 5] > 0
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, -1]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    aim = np.exp(-degrees(x) / 15)
    seq = np.arange(len(r))[:, None]

    def another(k):
        target = k.copy()
        for z in range(4, 0, -1):
            candidate = k // 5 * 5 + (k + z) % 5
            valid = live[seq[:, 0], candidate]
            target[valid] = candidate[valid]
        return target

    def allies(v, k, direction=0):
        own = 5 * (v[:, None] // 5) + np.arange(5)
        ok = (own != v[:, None]) & live[seq, own]
        dist = np.linalg.norm(x[seq, own, :3] - x[seq, v[:, None], :3], axis=2)
        near = ok * np.exp(-dist / 500)
        enemy = k[:, None]
        angle = aim[seq, own, enemy]
        direct = seen[seq, own, enemy]
        # The opponent keeps moving while the responder holds position,
        # or the responder moves toward an angle on a stationary opponent.
        edges = 5 * own + enemy % 5
        ray = grid[r[:, None], edges, direction]
        opened = ray[:, :, :, 0, :].any((2, 3)) | ray[:, :, :, :, 0].any((2, 3))
        gun = ready[seq, own] & ok
        return np.c_[
            ok.sum(1),
            near.max(1),
            near.sum(1),
            (direct & ok).sum(1),
            (near * angle).max(1),
            (opened & gun).sum(1),
            (opened * gun * angle).max(1),
        ]

    return dict(
        team=(allies(i, j), allies(j, i)),
        wrong=(allies(i, another(j)), allies(j, another(i))),
        reverse=(allies(i, j, 1), allies(j, i, 1)),
    )


def features(h, r, i, j, fields):
    active, static, project = paths(h, r, i, j)
    diff = directional(h, r, i, j)
    gear = readiness(h, r, i, j)
    allies = support(h, r, i, j)
    a, b = allies["team"]
    geom = np.c_[fields["same_features"][:, :20], diff["geometry"]]
    projected = np.c_[fields["current"], diff["forward"]]
    personal = np.c_[projected, active, static, project, gear["now"]]
    forms = dict(
        geometry=geom,
        paths=projected,
        personal=personal,
        counts=np.c_[personal, a[:, 0], b[:, 0]],
        near=np.c_[personal, a[:, :3], b[:, :3]],
        angles=np.c_[personal, a[:, :5], b[:, :5]],
        team=np.c_[personal, a, b],
        wrong=np.c_[personal, *allies["wrong"]],
        reverse=np.c_[personal, *allies["reverse"]],
        peer=np.c_[projected, active, static, project, gear["peer"][:, : gear["now"].shape[1]]],
    )
    # Column zero is a hypothetical T kill of CT, so evaluate CT allies.
    response = np.stack([b, a], 1)
    assert all(np.isfinite(x).all() for x in forms.values())
    return forms, response


def predict(x, y, tr, te, regularization=0.03):
    sc = StandardScaler().fit(x[tr])
    fit = LogisticRegression(C=regularization, max_iter=400).fit(sc.transform(x[tr]), y[tr])
    assert fit.n_iter_.max() < 400
    np.testing.assert_array_equal(fit.classes_, np.arange(len(fit.classes_)))
    return fit.predict_proba(sc.transform(x[te]))


def estimate(d, n, r, forms, response, label, trade, split):
    test = r >= n if split == "extra" else r < n
    partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
    no_reply = np.where(trade, 0, label)
    pred = {f"{goal}_{name}": np.full((len(r), 3), np.nan) for goal in ("kill", "net") for name in forms}
    pred["net_chain"] = np.full((len(r), 3), np.nan)
    pred["net_count"] = np.full((len(r), 3), np.nan)
    for _, name, tr, te in partitions:
        a, b = np.isin(r, tr), np.isin(r, te)
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        if not b.any():
            continue
        assert np.isnan(pred["net_chain"][b]).all()
        for key, x in forms.items():
            for goal, target in [("kill", label), ("net", no_reply)]:
                pred[f"{goal}_{key}"][b] = predict(x, target, a, b)
        # Estimate trade chance from realized training kills only. Evaluate
        # every test pair in BOTH directions regardless of future outcomes.
        victim_has_help = response[:, :, 0] > 0
        possible = (label[:, None] == np.array([1, 2])) & victim_has_help
        assert (possible[trade].any(1)).all()
        train = (a[:, None] & possible).ravel()
        check = (b[:, None] & victim_has_help).ravel()
        target = np.repeat(trade.astype(int), 2)
        for key, width in [("count", 1), ("chain", response.shape[2])]:
            x = response[:, :, :width].reshape(-1, width)
            prob = np.zeros(len(x))
            prob[check] = predict(x, target, train, check, 0.1)[:, 1]
            net = pred["kill_team"][b, 1:] * (1 - prob.reshape(-1, 2)[b])
            pred[f"net_{key}"][b] = np.c_[1 - net.sum(1), net]
    assert all(np.array_equal(np.isfinite(x).all(1), test) for x in pred.values())
    return {k: p[test] for k, p in pred.items()}


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, _, fields, _, masks = design(d, h)
    forms, response = features(h, r, i, j, fields)
    y, trade, lead = labels(r, i, j, h[:, -1, :, 5] > 0)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = r >= n if split == "extra" else r < n
        with np.load(OUT / f"gaplanehold-{split}-local.npz") as cache:
            for key, v in dict(r=r, i=i, j=j, quiet=masks["quiet"]).items():
                np.testing.assert_array_equal(cache[key], v[test])
            quiet = cache["quiet"]
            alert = calls(rd[test], sec[test], cache["both"], quiet, 0.5)
        pred = estimate(d, n, r, forms, response, y, trade, split)
        np.savez_compressed(
            OUT / f"gapconsequence-{split}-local.npz", r=r[test], i=i[test], j=j[test], quiet=quiet, **pred
        )
        first = np.zeros(test.sum(), bool)
        first[alert] = True
        if split != "extra":
            counts = (len(alert), (y[test][alert] > 0).sum(), trade[test][alert].sum())
            assert counts == dict(teams=(336, 196, 29), maps=(338, 198, 28))[split], counts
        g = pd.factorize(d.series.iloc[r[test]])[0]
        m = g.max() + 1
        w = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        for goal, target in [("kill", y[test]), ("net", np.where(trade[test], 0, y[test]))]:
            truth = np.eye(3)[target]
            ps = {k.split("_", 1)[1]: p for k, p in pred.items() if k.startswith(goal + "_")}
            for p in ps.values():
                assert (p >= -1e-10).all()
                np.testing.assert_allclose(p.sum(1), 1)
            losses = {k: ((truth - p) ** 2).sum(1) for k, p in ps.items()}
            for scope, mask in dict(all=quiet | ~quiet, quiet=quiet, first=first).items():
                group = g[mask]
                den = w @ np.bincount(group, minlength=m)
                for k, loss in losses.items():
                    ref = dict(
                        geometry="geometry",
                        paths="geometry",
                        personal="paths",
                        peer="paths",
                        counts="personal",
                        near="counts",
                        angles="near",
                        wrong="near",
                        reverse="angles",
                        team="personal",
                        chain="team",
                        count="team",
                    )[k]
                    delta = losses[ref][mask] - loss[mask]
                    total = np.bincount(group, delta, minlength=m)
                    lo, hi = np.quantile((w @ total) / den, [0.025, 0.975])
                    audit = {}
                    if k in ("team", "chain"):
                        for baseline in (
                            ["near", "angles", "wrong", "reverse"] if k == "team" else ["count", "personal"]
                        ):
                            diff = losses[baseline][mask] - loss[mask]
                            sample = (w @ np.bincount(group, diff, minlength=m)) / den
                            audit["vs_" + baseline] = diff.mean()
                            audit[baseline + "_low"], audit[baseline + "_high"] = np.quantile(sample, [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            goal=goal,
                            scope=scope,
                            model=k,
                            ref=ref,
                            n=mask.sum(),
                            events=(target[mask] > 0).sum(),
                            trades=trade[test][mask].sum(),
                            early=((target[mask] > 0) & (lead[test][mask] >= 64)).sum(),
                            brier=loss[mask].mean(),
                            gain=delta.mean(),
                            low=lo,
                            high=hi,
                            improved=(total > 0).sum(),
                            vs_geometry=losses["geometry"][mask].mean() - loss[mask].mean(),
                            **audit,
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapconsequence.csv", index=False)
    print(out.query("scope=='quiet' and goal=='net' and model=='team'").round(6).T.to_string())


if __name__ == "__main__":
    main()
