"""Forecast two-second survivor losses and integrate over all 512 death masks."""

import numpy as np
import pandas as pd
from worldfocus16 import OUT, align, compare, design, development, expit, fit, inputs


def resource(ids, i, role, models, bank):
    _, v, tick, r = ids
    with np.load(OUT / "deltarole-local.npz") as t:
        j = pd.Index(t["r"]).get_indexer(r)
        assert (j >= 0).all()
        np.testing.assert_array_equal(t["tick"][j], tick)
        now = t["x"][j, -1]
    d = development()[0]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    dead = np.zeros(now.shape[:2], bool)
    damage = np.zeros_like(dead, float)
    for h, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, _, b, _, kind, dmg = log[lo:hi].T
        dt = stamp - tick[h]
        ok = (dt > 0) & (dt <= 128) & (b >= 0)
        dead[h, b[ok & (kind == 1)]] = True
        hit = ok & (kind == 0) & (dmg > 0)
        np.add.at(damage[h], b[hit], dmg[hit])
    n = len(r)
    u, a = np.where(now[:, :, 5] > 0)
    assert len(u) == n * 9 and not dead[now[:, :, 5] <= 0].any()
    hp = now[u, a, 5] / 100
    gear = now[u, a, 7] / 4500
    loss = np.minimum(hp, damage[u, a] / 100)
    death = dead[u, a]
    loss[death] = hp[death]
    print("deaths", death.sum(), "hurt survivors", (loss[~death] > 0).sum(), flush=True)
    loc = np.full((n, 10), -1)
    loc[u, a] = np.arange(len(u))
    target = loc[i, v]
    assert (target >= 0).all()

    def pool(x):
        out = np.zeros((len(u), x.shape[1]))
        np.maximum.at(out, target, x)
        return out

    base = np.c_[np.ones(len(u)), a < 5, hp, gear, now[u, a, 6] / 100, pool(role[:, [2, 0]])]

    def features(x):
        return np.c_[base, pool(x[:, 9:])]

    pose = features(models["space"])
    movement = features(models["move"])
    aim = features(models["aim"])
    cue = features(models["cue"])
    swing = features(bank["pair"])
    z = bank["pair"]
    assert z.shape[1] == models["cue"].shape[1] + 4
    # Same opponent for all comparisons before pooling.
    aim0 = models["aim"][:, -4:]
    risk = z[:, -3]
    reply = z[:, -1]
    shots = z[:, -12:-4]
    contact = z[:, -4]
    relative = np.c_[
        risk - reply,
        aim0[:, 0] - aim0[:, 1],
        z[:, 11] - z[:, 12],
        z[:, 13] - z[:, 14],
        shots[:, 0] - shots[:, 4],
        shots[:, 2] - shots[:, 6],
    ]
    pressure = np.zeros(len(u))
    np.add.at(pressure, target, risk)
    duel = np.c_[
        swing,
        pool(np.maximum(relative, 0) * contact[:, None]),
        pool(np.maximum(-relative, 0) * contact[:, None]),
        pressure,
    ]
    wrong = np.arange(len(u))
    for h in range(n):
        for k in [0, 1]:
            team = loc[h, k * 5 : k * 5 + 5]
            ix = team[team >= 0]
            wrong[ix] = np.roll(ix, 1)
    assert (u[wrong] == u).all() and (a[wrong] // 5 == a // 5).all()
    return (
        u,
        a,
        hp,
        gear,
        death,
        loss,
        wrong,
        dict(base=base, pose=pose, move=movement, aim=aim, cue=cue, swing=swing, duel=duel),
    )


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    u, a, hp, gear, death, loss, wrong, xs = resource(ids, i, role, models, bank)
    n = len(g)

    def grid(z):
        return z.reshape(n, 9)

    sign = np.where(a < 5, 1.0, -1.0)
    resources = np.stack([grid(sign), grid(sign * gear), grid(sign * hp)], 2)
    states = ((np.arange(512)[:, None] >> np.arange(9)) & 1).astype(float)
    actual = np.einsum("ij,ijk->ik", grid(death), resources)
    truth = np.c_[actual[:, :2], grid(sign * loss).sum(1)]
    tests = [
        ("pose", "base"),
        ("move", "pose"),
        ("aim", "move"),
        ("cue", "aim"),
        ("swing", "cue"),
        ("swing", "wrong"),
        ("swing", "base"),
        ("duel", "swing"),
        ("duel", "base"),
    ]
    # Learn side shares conditional on an event, separately from predicted volume.
    side = sign > 0

    def side_features(x):
        a = x[:, 1:]
        blocks = []
        for mask in [side, ~side]:
            values = (a * mask[:, None]).reshape(n, 9, -1)
            blocks.append(np.c_[values.max(1), values.sum(1)])
        return np.c_[np.ones(n), blocks[0] - blocks[1]]

    rows = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)

        def coeff(x, tr=tr, fold=fold):
            return fit(x, win * 0.998 + 0.001, np.arange(n), tr.astype(float), True, pen=20)[fold]

        direct = expit((coeff(ctx) * ctx).sum(1))
        w = coeff(np.c_[ctx, actual])
        logit = (w[:, :-3] * ctx).sum(1)
        value = expit(logit[:, None] + np.einsum("njk,nk,sj->ns", resources, w[:, -3:], states))
        winners = {"direct": ((direct - win) ** 2)[:, None]}
        scores = {}
        for name, x in xs.items():

            def estimate(target, ok, x=x, tr=tr, fold=fold):
                j = u[ok]
                co = fit(x[ok], target[ok], np.arange(len(j)), tr[:, j].astype(float), True, pen=35)
                return expit(np.einsum("ij,ij->i", co[fold[u]], x))

            p = estimate(death, hp > 0)
            q = estimate(loss / hp, ~death)
            options = {name: (p, q)}
            if name == "swing":
                options["wrong"] = (p[wrong], q[wrong])
            for key, (risk, frac) in options.items():
                hurt = hp * (risk + (1 - risk) * frac)
                if key == "swing":
                    swingrisk = risk
                    swinghurt = hurt
                forecast = np.c_[grid(sign * risk).sum(1), grid(sign * gear * risk).sum(1), grid(sign * hurt).sum(1)]
                scores[key] = np.c_[
                    grid((risk - death) ** 2).mean(1),
                    grid((hurt - loss) ** 2).mean(1),
                    (forecast - truth) ** 2,
                    (grid(risk - death).sum(1)) ** 2,
                    (grid(hurt - loss).sum(1)) ** 2,
                ]
                prob = grid(risk).clip(1e-10, 1 - 1e-10)
                mass = np.exp(np.log(prob) @ states.T + np.log1p(-prob) @ (1 - states).T)
                np.testing.assert_allclose(mass.sum(1), 1, atol=1e-6)
                winners[key] = (((mass * value).sum(1) - win) ** 2)[:, None]
        totals = np.c_[grid(death).sum(1), grid(loss).sum(1)]
        forecast_totals = np.c_[grid(swingrisk).sum(1), grid(swinghurt).sum(1)]
        net = truth[:, [0, 2]]
        shares = {"even": net**2, "pooled": scores["swing"][:, [2, 4]], "base": scores["base"][:, [2, 4]]}
        for key in ["base", "swing", "duel"]:
            z = side_features(xs[key])
            probs = []
            for volume, balance in zip(totals.T, net.T, strict=True):
                fraction = 0.5 * (1 + balance / volume.clip(min=1e-8))
                co = fit(z, fraction, np.arange(n), tr * volume, True, pen=100)
                probs.append(expit((co[fold] * z).sum(1)))
            shares[key + "_share"] = ((2 * np.column_stack(probs) - 1) * forecast_totals - net) ** 2
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "share",
            split,
            shares,
            [(key, v) for key in ["base_share", "swing_share", "duel_share"] for v in ["pooled", "base", "even"]],
            ["net_deaths", "net_hp"],
        )
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "opening",
            split,
            scores,
            tests,
            ["death", "hp", "net_deaths", "net_gear", "net_hp", "total_deaths", "total_hp"],
        )
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "opening",
            split,
            winners,
            tests + [("swing", "direct"), ("base", "direct"), ("duel", "direct")],
            ["win"],
        )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldresource16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
