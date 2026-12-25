"""Estimated smoke and gunfire interactions at either stage of a two-kill race. Development only."""

from math import comb

import numpy as np
import pandas as pd
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldmany16 import race
from worldproject16 import project
from worldrotategate16 import main as run


def main():
    rows = []
    alerts = []
    warnings = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        # Reuse current pose in the optional future diagnostic slot. No future poses read.
        rays = project(d, r, old, now, now, u, s, v)
        np.testing.assert_array_equal(rays[:, 0], wall[:, 2])
        t = core()
        cue, _ = signals(d, t, r)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        smoke = clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25))
        fog = obscured(smoke, u, eye[u, s], body[u, v])
        designs = {}
        for name, k, screen in [("forward", 1, False), ("dry", 1, False), ("clear", 1, True), ("peer", 3, True)]:
            z = rays[:, k]
            local = np.c_[z, z & ~wall[:, 2], z * ready * aim]
            if name != "forward":
                active = ready & ~fog if screen else ready
                current = active & wall[:, 2]
                future = active & z
                shot = cue[u, s, 0]
                local = np.c_[local, current * aim, current * shot, future, future * aim, future * shot]
            designs[name] = np.c_[edge, local, local[rev]]
        # Early damage to the first victim by the first killer is a training label.
        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            events = f["events"]
        hit = np.zeros((n, 10, 10), bool)
        for h0, key in enumerate(keys):
            lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = events[lo:hi].T
            delta = stamp - t["tick"][h0]
            legal = (
                (delta > 16)
                & (delta <= 32)
                & (gun == 1)
                & (kind == 0)
                & (dmg > 0)
                & (src >= 0)
                & (dst >= 0)
                & (src // 5 != dst // 5)
            )
            hit[h0, src[legal], dst[legal]] = True
        early = hit[u, s, v]
        train = first[i]
        h, grp = np.unique(i[train], return_inverse=True)

        def total(z):
            return np.bincount(u, z, minlength=n)

        attack = v == opener[u]
        trade = total((dt <= 128) & attack)
        lead = total(dt * (dt <= 128) * attack)
        two = total(second)
        reply = s[i] == v[j]

        def mass(z):
            return np.bincount(u[i], z, minlength=n)

        traded = mass(first[i] & second[j] & reply)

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
            losses = {}
            paths = {}

            def evaluate(name, a, b):
                stop = a / (1 + np.bincount(i, b, minlength=len(a)))
                joint = stop[i] * b
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(a)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                if name == "base":
                    np.testing.assert_allclose(q, prob)
                win = forecast(extra, prob=q)
                if name in ("base", "joint", "impact"):
                    paths[name] = (a, b, q, win)
                if name == "base":
                    np.testing.assert_allclose(win, winner)
                est = (by_path * q[:, :, None]).sum(1)
                deaths = q @ sets
                risk = deaths[np.arange(n), opener]
                np.testing.assert_allclose(risk, total(a * attack) + mass(joint * attack[j]), atol=1e-9)
                err = est - goal
                second_pred = np.bincount(j, joint, minlength=len(u))
                losses[name] = np.c_[
                    total((a - first) ** 2) + total(a - first) ** 2,
                    total((second_pred - second) ** 2) + total(second_pred - second) ** 2,
                    (mass(joint) - two) ** 2,
                    (mass(joint * reply) - traded) ** 2,
                    (risk - trade) ** 2,
                    ((deaths - sets[target]) ** 2).sum(1),
                    (win - y) ** 2,
                    (err**2).sum(1) + err.sum(1) ** 2,
                    err.sum(1) ** 2,
                ]
                for cutoff in [0.35, 0.5, 0.65]:
                    flag = use & (risk >= cutoff)
                    ok = flag & (trade > 0)
                    alerts.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            events=trade[use].sum(),
                            calls=flag.sum(),
                            expected=risk[flag].sum(),
                            hits=ok.sum(),
                            errors=(flag & ~ok).sum(),
                            median_s=np.median(lead[ok] - 16) / 64,
                            half_s=(ok & (lead >= 48)).sum(),
                        )
                    )
                print(split, name, flush=True)

            evaluate("base", p, rate)
            stages = {}
            for key, x in designs.items():
                a = race(x, first, u, w, fold)
                coef = np.vstack(
                    [
                        fit(x[j[train]], second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32)
                        for l in range(0, len(w), 6)
                    ]
                )
                b = np.exp((x * coef[fold[u]]).sum(1))[j]
                stages[key] = (a, b)
                if key == "clear":
                    evaluate("first", a, stages["dry"][1])
                    evaluate("second", stages["dry"][0], b)
                    obs = np.flatnonzero(first)
                    wf = w[:, u[obs]]
                    beta = fit(x[obs], early[obs], np.arange(len(obs)), wf, True, pen=32)
                    risk = expit((x * beta[fold[u]]).sum(1))
                    prior = ((wf @ early[obs]) / wf.sum(1))[fold[u]]
                    # Early impact may alter the propensity of a repeat kill or a reply.
                    effects = np.c_[np.ones(len(i)), reply, s[i] == s[j]]
                    train_x = np.c_[x[j[train]], effects[train] * (early[i[train], None] * 2.0 - 1.0)]
                    beta2 = np.vstack(
                        [
                            fit(train_x, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32)
                            for l in range(0, len(w), 6)
                        ]
                    )
                    raw = (x * beta2[fold[u], :-3]).sum(1)[j]
                    shift = np.zeros_like(raw)
                    for col in range(3):
                        shift += effects[:, col] * beta2[fold[u[i]], col - 3]
                    odds = [np.exp(raw + shift), np.exp(raw - shift)]
                    scale = [1 / (1 + np.bincount(i, z, minlength=len(a))) for z in odds]
                    # Reverse the factorization. First predict early hit plus kill directly.
                    # For the complement, estimate the remaining edge or no unique kill.
                    direct = race(x, first & early, u, w, fold)
                    remain = race(x, first & ~early, u, w * (total(first & early) == 0), fold)
                    other = (1 - total(direct)[u]) * remain
                    joint = direct + other
                    assert (total(joint) <= 1 + 1e-9).all()
                    scores = {}
                    for label, pr, marginal in [
                        ("impact", risk, a),
                        ("constant", prior, a),
                        ("reverse", 1 - risk, a),
                        ("joint", direct / joint, joint),
                        ("mix", (direct + a * risk) / (a + joint), 0.5 * (a + joint)),
                    ]:
                        left = pr * scale[0]
                        right = (1 - pr) * scale[1]
                        mix = (left[i] * odds[0] + right[i] * odds[1]) / (left + right)[i]
                        np.testing.assert_allclose(1 / (1 + np.bincount(i, mix, minlength=len(a))), left + right)
                        evaluate(label, marginal, mix)
                        err = marginal * pr - (first & early)
                        event = total(first & early) > 0
                        confidence = total(marginal * pr)
                        for cutoff in [0.2, 0.35, 0.5, 0.65]:
                            flag = use & (confidence >= cutoff)
                            ok = flag & event
                            kill_time = (total(first * dt)[ok] - 16) / 64
                            warnings.append(
                                dict(
                                    split=split,
                                    model=label,
                                    threshold=cutoff,
                                    reads=use.sum(),
                                    events=(event & use).sum(),
                                    calls=flag.sum(),
                                    expected=confidence[flag].sum(),
                                    hits=ok.sum(),
                                    errors=(flag & ~event).sum(),
                                    median_kill_s=np.median(kill_time) if ok.any() else np.nan,
                                    half_s=(kill_time >= 0.5).sum(),
                                )
                            )
                        scores[label] = np.c_[total(err) ** 2, total(err) ** 2 + total(err**2)]
                    compare(
                        rows,
                        meta,
                        g,
                        use,
                        16,
                        "early",
                        split,
                        scores,
                        [
                            ("impact", "constant"),
                            ("impact", "reverse"),
                            ("joint", "impact"),
                            ("mix", "impact"),
                            ("mix", "joint"),
                        ],
                        ["event", "directed"],
                    )
                evaluate(key, a, b)
            tests = [("clear", k) for k in ["base", "peer", "first", "second", "dry", "forward"]] + [
                ("first", "dry"),
                ("second", "dry"),
                ("forward", "base"),
            ]
            tests.extend([("impact", k) for k in ["clear", "constant", "reverse", "base"]])
            tests.extend(
                [(k, ref) for k in ("joint", "mix") for ref in ("base", "impact", "clear")] + [("mix", "joint")]
            )
            # Attribute changes in squared loss across all orders of replacing factors.
            for ref in ("base", "impact"):

                def parts(name, paths=paths):
                    a, b, _, _ = paths[name]
                    return total(a)[u], (a + a[rev]) / total(a)[u], a / (a + a[rev]), b

                left, right = parts(ref), parts("joint")

                def integrate(code, left=left, right=right):
                    mass0, pair0, dir0, b0 = [right[k] if code & (1 << k) else left[k] for k in range(4)]
                    a0 = mass0 * pair0 * dir0
                    np.testing.assert_allclose(total(a0)[u], mass0)
                    stop = a0 / (1 + np.bincount(i, b0, minlength=len(a0)))
                    q = np.zeros_like(prob)
                    q[:, 0] = 1 - total(a0)
                    np.add.at(q, (u, 1 + v), stop)
                    np.add.at(q, (u[i], lookup[v[i], v[j]]), stop[i] * b0)
                    np.testing.assert_allclose(q.sum(1), 1)
                    return (forecast(extra, prob=q) - y) ** 2

                loss = np.stack([integrate(k) for k in range(16)])
                np.testing.assert_allclose(loss[0], (paths[ref][3] - y) ** 2, atol=1e-10)
                np.testing.assert_allclose(loss[-1], (paths["joint"][3] - y) ** 2, atol=1e-10)
                phi = np.stack(
                    [
                        sum((loss[m | bit] - loss[m]) / (4 * comb(3, m.bit_count())) for m in range(16) if not m & bit)
                        for bit in [1, 2, 4, 8]
                    ],
                    1,
                )
                np.testing.assert_allclose(phi.sum(1), loss[-1] - loss[0], atol=1e-12)
                compare(
                    rows,
                    meta,
                    g,
                    use,
                    16,
                    "attribution",
                    split,
                    {"joint": phi, ref: np.zeros_like(phi)},
                    [("joint", ref)],
                    ["occurrence", "duel", "direction", "continuation"],
                )
            # Current edge inputs pooled by shooter side. Keep the same vector for both heads.
            x = designs["clear"]
            ids = u * 2 + (s >= 5)
            high = np.full((n * 2, x.shape[1]), -np.inf)
            np.maximum.at(high, ids, x)
            avg = np.zeros_like(high)
            np.add.at(avg, ids, x)
            avg /= np.bincount(ids)[:, None]
            pool = np.c_[high[::2] - high[1::2], avg[::2] - avg[1::2]]
            assert np.isfinite(pool).all()
            vals = {k: ((obj[3] - y) ** 2)[:, None] for k, obj in paths.items()}
            for scale in (1, 3):
                state = np.c_[context, extra[:, 0, 3:8], pool]
                pen = 30 * scale
                direct_co = fit(state, y * 0.998 + 0.001, np.arange(n), w, True, pen=pen)[fold]
                vals["direct" + str(scale)] = ((expit((state * direct_co).sum(1)) - y) ** 2)[:, None]
                transition = np.concatenate([extra[:, :, :3], extra[:, :, 8:]], axis=2)
                design = np.c_[state, transition[np.arange(n), target]]
                coef = fit(design, y * 0.998 + 0.001, np.arange(n), w, True, pen=pen)[fold]
                raw = (state * coef[:, : state.shape[1]]).sum(1)[:, None] + np.einsum(
                    "nmk,nk->nm", transition, coef[:, state.shape[1] :]
                )
                for key in ["base", "joint"]:
                    value = (paths[key][2] * expit(raw)).sum(1)
                    vals[key + str(scale)] = ((value - y) ** 2)[:, None]
            tests_head = (
                [(k + t, "direct" + t) for k in ["base", "joint"] for t in ["1", "3"]]
                + [("joint" + t, "joint") for t in ["1", "3"]]
                + [("joint", "direct" + t) for t in ["1", "3"]]
            )
            compare(rows, meta, g, use, 16, "heads", split, vals, tests_head, ["win"])
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "all",
                split,
                losses,
                tests,
                ["pair", "second_pair", "two", "reply", "trade", "survival", "win", "plant_site", "plant"],
            )

        return score

    run(chain=chain)
    pd.DataFrame(warnings).to_csv(OUT / "worldsmokechain16_early.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldsmokechain16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldsmokechain16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
