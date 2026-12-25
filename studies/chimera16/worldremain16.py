"""Marginalize remaining trade time and test wound-specific trades. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldinertia16 import hits
from worldtargetchoice16 import main as run


def main():
    rows = []
    calls = []

    def clock(
        u,
        s,
        v,
        first,
        second,
        dt,
        stamp,
        hit,
        edge,
        i,
        j,
        lookup,
        access,
        projected,
        aim,
        near,
        shot,
        step,
        rev,
        ready,
        now,
        wrong,
    ):
        n = len(now)
        t = core()
        hurt = hits(development()[0], t["r"], t, u, s, v) / 100
        wounded = (100 - now[u, s, 5]) / 100
        roles = np.c_[np.ones(len(i)), s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5]
        pair = first[i] & second[j]
        train = first[i]
        ids, grp = np.unique(i[train], return_inverse=True)

        def total(z):
            return np.bincount(u, z, minlength=n)

        def group(z):
            return np.bincount(i, z, minlength=len(u))

        def victim(z):
            return np.bincount(u * 10 + v, z, minlength=n * 10).reshape(n, 10)

        trade = total(group(pair * roles[:, 2]))
        lead = total(group(pair * roles[:, 2] * dt[j]))
        bins = np.digitize(dt, [48, 80, 112])
        duration = np.log(np.array([96.0, 64.0, 32.0, 8.0]) / 48)

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            def binary(mask, label):
                a = np.flatnonzero(mask)
                b = fit(edge[a], label[a], np.arange(len(a)), w[:, u[a]], True, pen=32)
                return expit((edge * b[fold[u]]).sum(1))

            def timing(transfer):
                q = np.zeros((len(u), 4))
                q[:, 0] = (
                    binary(hit, stamp < 48) * binary(first & (stamp < 48), bins == 0)
                    if transfer
                    else binary(first, bins == 0)
                )
                for k in [1, 2]:
                    q[:, k] = (1 - q.sum(1)) * binary(first & (bins >= k), bins == k)
                q[:, 3] = 1 - q.sum(1)
                assert q.min() > -1e-8
                return q

            conditional = timing(True)
            direct = timing(False)
            weights = w[:, u[ids]]
            flat = ((weights @ np.eye(4)[bins[ids]]) / weights.sum(1)[:, None])[fold[u]]
            losses = {}

            def evaluate(name, stop, joint):
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(p)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                np.testing.assert_allclose(stop + group(joint), p, atol=1e-9)
                win = forecast(extra, prob=q)
                if name == "site":
                    np.testing.assert_allclose(win, winner)
                err = np.bincount(j, joint, minlength=len(u)) - second
                risk = total(group(joint * roles[:, 2]))
                losses[name] = np.c_[
                    total(err**2) + total(err) ** 2,
                    (victim(err) ** 2).sum(1) + total(err) ** 2,
                    total(err) ** 2,
                    (risk - trade) ** 2,
                    (win - y) ** 2,
                ]
                for cutoff in [0.05, 0.1, 0.2]:
                    flag = use & (risk >= cutoff)
                    good = flag & (trade > 0)
                    times = (lead[good] - 16) / 64
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            events=trade[use].sum(),
                            calls=flag.sum(),
                            expected=risk[flag].sum(),
                            hits=good.sum(),
                            errors=(flag & ~good).sum(),
                            median_s=np.median(times) if len(times) else np.nan,
                            half_s=(times >= 0.5).sum(),
                        )
                    )

            stop = p / (1 + group(rate))
            evaluate("site", stop, stop[i] * rate)
            for kind in ["time", "wound", "swap", "single", "health", "recent"]:
                role = roles[:, :1] if kind == "single" else roles
                z = role[train] * duration[bins[i[train]], None]
                if kind in ["wound", "swap", "health", "recent"]:
                    k = rev[wrong[rev]] if kind == "swap" else np.arange(len(u))
                    # Swap the first shooter with a live ally, keeping the victim fixed.
                    assert (v[k] == v).all()
                    features = np.c_[wounded[k], hurt[rev[k]], hurt[rev[k]] > 0]
                    if kind == "health":
                        features = features[:, :1]
                    if kind == "recent":
                        features = features[:, 1:]
                    width = features.shape[1]
                    z = np.c_[z, features[i[train]] * roles[train, 2, None], features[i[train]] * roles[train, 1, None]]
                x = np.c_[edge[j[train]], z]
                b = np.vstack(
                    [fit(x, second[j[train]], grp, weights[l : l + 6], True, pen=32) for l in range(0, len(w), 6)]
                )
                cut = edge.shape[1]
                raw = (edge * b[fold[u], :cut]).sum(1)[j]
                effect = np.zeros(len(i))
                for col in range(role.shape[1]):
                    effect += role[:, col] * b[fold[u[i]], cut + col]
                if kind in ["wound", "swap", "health", "recent"]:
                    raw += (
                        roles[:, 2] * (features * b[fold[u], -2 * width : -width]).sum(1)[i]
                        + roles[:, 1] * (features * b[fold[u], -width:]).sum(1)[i]
                    )
                variants = {kind: conditional}
                if kind == "time":
                    variants.update(flat=flat, direct=direct)
                stops = {k: np.zeros(len(u)) for k in variants}
                joints = {k: np.zeros(len(i)) for k in variants}
                for col, dur in enumerate(duration):
                    odds = np.exp(raw + effect * dur)
                    scale = p / (1 + group(odds))
                    for key, gate in variants.items():
                        mass = scale * gate[:, col]
                        stops[key] += mass
                        joints[key] += mass[i] * odds
                for key in variants:
                    evaluate(key, stops[key], joints[key])
            tests = (
                [("time", k) for k in ["site", "single", "flat", "direct"]]
                + [("wound", k) for k in ["time", "swap", "site", "health", "recent"]]
                + [("health", "time"), ("recent", "time")]
            )
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "remaining",
                split,
                losses,
                tests,
                ["second", "victim", "two", "trade", "winner"],
            )
            print(split, flush=True)

        return score

    run(clock=clock)
    pd.DataFrame(rows).to_csv(OUT / "worldremain16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldremain16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
