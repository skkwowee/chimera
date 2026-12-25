"""Target choice given a candidate shooter, with paired duel controls. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldproject16 import project
from worldrotategate16 import main as run


def main(priority=None, clock=None):
    rows = []
    alerts = []
    choices = []
    ranking = []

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
        active = ready & ~fog
        access = active & wall[:, 2]
        projected = active & rays[:, 1]
        shot, step = cue[u, s].T
        local = np.c_[access * aim, projected, projected * aim, access * shot, projected * shot]
        base = np.c_[edge, local, local[rev]]
        shooter = u * 10 + s

        def sum_by(z, key=shooter):
            return np.bincount(key, z, minlength=10 * n)[key]

        count = sum_by(np.ones(len(u)))

        # All other enemies of a shooter can potentially cover the focal target.
        def others(z):
            return sum_by(z) - z

        near = np.exp(-np.linalg.norm(now[u, s, :3] - now[u, v, :3], axis=1) / 600)
        alternate = np.c_[
            others(access * aim),
            others(projected * aim),
            others(active * near),
            others(aim * shot[rev]),
            others(aim * step[rev]),
        ]
        cover = np.c_[
            others((access * aim)[rev]),
            others((projected * aim)[rev]),
            others((access * shot)[rev]),
            others((projected * near)[rev]),
        ]
        ally = cover[rev]
        peer = rotate(old[:, :, 5] > 0)
        ids = np.full((n, 10, 10), -1)
        ids[u, s, v] = np.arange(len(u))
        wrong = ids[u, s, peer[u, v]]
        assert (wrong >= 0).all()

        # Suppression by another threat should matter most for targets with an open line.
        def features(k):
            return np.c_[alternate[k], cover[k], ally[k], alternate[k] * access[:, None], cover[k] * aim[:, None]]

        variants = {
            "plain": base,
            "choice": np.c_[base, alternate],
            "cover": np.c_[base, cover, ally],
            "full": np.c_[base, features(np.arange(len(u)))],
            "wrong": np.c_[base, features(wrong)],
        }
        eligible = (sum_by(first) > 0) & (count > 1)
        order = np.flatnonzero(eligible)
        order = order[np.argsort(shooter[order], kind="stable")]
        keys, groups = np.unique(shooter[order], return_inverse=True)
        # Each live shooter can supply one next damage event. Ignore tied first victims.
        ids0 = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            events = f["events"]
        stamps = np.full((n, 10, 10), 999)
        for h0, key in enumerate(ids0):
            lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = events[lo:hi].T
            delta = stamp - t["tick"][h0]
            legal = (
                (delta > 16)
                & (delta <= 128)
                & (gun == 1)
                & (kind == 0)
                & (dmg > 0)
                & (src >= 0)
                & (dst >= 0)
                & (src // 5 != dst // 5)
            )
            np.minimum.at(stamps[h0], (src[legal], dst[legal]), delta[legal])
        hit = (stamps[u, s, v] == stamps.min(2)[u, s]) & (stamps[u, s, v] < 999)
        hit &= sum_by(hit) == 1
        hit_order = np.flatnonzero((sum_by(hit) > 0) & (count > 1))
        hit_order = hit_order[np.argsort(shooter[hit_order], kind="stable")]
        hit_keys, hit_groups = np.unique(shooter[hit_order], return_inverse=True)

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

        if clock is not None:
            return clock(
                u,
                s,
                v,
                first,
                second,
                dt,
                stamps[u, s, v],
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
            )
        if priority is not None:
            return priority(
                u,
                s,
                v,
                rev,
                now,
                ready,
                access,
                projected,
                aim,
                near,
                shot,
                step,
                wrong,
                hit,
                stamps,
                first,
                i,
                j,
                lookup,
            )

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
            target_scores = {}
            cond = use & (total(first & (count > 1)) > 0)
            shooter_prob = sum_by(p)
            selected = sum_by(first) > 0

            def assess(name, share):
                np.testing.assert_allclose(sum_by(share), 1)
                if name != "uniform":
                    peak = np.zeros(n * 10)
                    np.maximum.at(peak, shooter, share)
                    for task, truth in [("kill", first), ("damage", hit)]:
                        for scope, mask in [
                            ("all", count > 1),
                            ("multiple_lines", sum_by(access) > 1),
                            ("no_line", sum_by(access) == 0),
                        ]:
                            test = truth & use[u] & (count > 1) & mask
                            high = peak[shooter[test]]
                            choices.append(
                                dict(
                                    split=split,
                                    model=name,
                                    task=task,
                                    scope=scope,
                                    events=test.sum(),
                                    correct=(share[test] == high).sum(),
                                    ties=(sum_by(share == peak[shooter])[test] > 1).sum(),
                                    expected=high.sum(),
                                    chance=(1 / count[test]).sum(),
                                )
                            )
                target_scores[name] = total(selected * (share - first) ** 2)[:, None]

            assess("base", p / shooter_prob)
            assess("uniform", 1 / count)
            models = {
                **variants,
                "damage": variants["full"],
                "damage_plain": base,
                "weak": variants["full"],
                "strong": variants["full"],
            }
            for key, x in models.items():
                if key.startswith("damage"):
                    coef = fit(x[hit_order], hit[hit_order], hit_groups, w[:, hit_keys // 10], False, pen=32)
                else:
                    coef = fit(
                        x[order],
                        first[order],
                        groups,
                        w[:, keys // 10],
                        False,
                        pen={"weak": 8, "strong": 96}.get(key, 32),
                    )
                logits = (x * coef[fold[u]]).sum(1)
                peak = np.full(n * 10, -np.inf)
                np.maximum.at(peak, shooter, logits)
                odds = np.exp(logits - peak[shooter])
                share = odds / sum_by(odds)
                assess(key, share)
                pred = shooter_prob * share
                np.testing.assert_allclose(sum_by(pred), shooter_prob)
                evaluate(key, pred, rate)
                # Swap only unordered pair shares. Keep event mass and original direction.
                duel = (pred + pred[rev]) * p / (p + p[rev])
                np.testing.assert_allclose(total(duel), total(p))
                evaluate(key + "_duel", duel, rate)
            compare(
                rows,
                meta,
                g,
                cond,
                16,
                "given_shooter",
                split,
                target_scores,
                [
                    ("base", "uniform"),
                    ("plain", "base"),
                    ("full", "plain"),
                    ("choice", "plain"),
                    ("cover", "plain"),
                    ("full", "wrong"),
                    ("damage", "base"),
                    ("damage", "damage_plain"),
                    ("damage", "full"),
                    ("weak", "base"),
                    ("strong", "base"),
                    ("full", "base"),
                ],
                ["victim"],
            )
            # Separate the uncertainty about the killer from target choice.
            slots, inv = np.unique(shooter, return_inverse=True)
            events = total(first) > 0

            def rank(name, pr):
                norm = pr / total(pr)[u]
                for task, ids0 in [("shooter", shooter), ("victim", 10 * u + v), ("pair", np.arange(len(u)))]:
                    by_id = np.bincount(ids0, norm)[ids0]
                    peak = np.zeros(n)
                    np.maximum.at(peak, u, by_id)
                    for scope, sel in [("all", use & events), ("multiple_targets", cond)]:
                        ranking.append(
                            dict(
                                split=split,
                                model=name,
                                task=task,
                                scope=scope,
                                events=sel.sum(),
                                correct=(sel & (total(first * by_id) == peak)).sum(),
                                expected=peak[sel].sum(),
                            )
                        )

            rank("base", p)
            alive_u = slots // 10
            killer = np.bincount(inv, first) > 0
            pooled = np.full((len(slots), base.shape[1]), -np.inf)
            np.maximum.at(pooled, inv, base)
            summary = np.c_[pooled, np.bincount(inv, access), np.bincount(inv, projected)]
            # Conditional softmax among live shooters on observed first kills.
            ind = np.flatnonzero(events[alive_u])
            observed_u, grp0 = np.unique(alive_u[ind], return_inverse=True)
            for name, features in [("max", summary), ("small", summary[:, -12:])]:
                coef = fit(features[ind], killer[ind], grp0, w[:, observed_u], False, pen=32)
                logits = (features * coef[fold[alive_u]]).sum(1)
                peak = np.full(n, -np.inf)
                np.maximum.at(peak, alive_u, logits)
                z = np.exp(logits - peak[alive_u])
                mass0 = z / np.bincount(alive_u, z)[alive_u]
                pred = total(p)[u] * mass0[inv] * p / shooter_prob
                np.testing.assert_allclose(total(pred), total(p))
                rank(name, pred)
                evaluate(name, pred, rate)
            # Sensitivity to shooter confidence at fixed event and conditional target probabilities.
            for name, power in [("soft", 0.8), ("mild", 0.9), ("sharp", 1.15)]:
                share = shooter_prob**power
                pred = total(p)[u] * share / total(share / count)[u] * p / shooter_prob
                np.testing.assert_allclose(total(pred), total(p))
                rank(name, pred)
                evaluate(name, pred, rate)
            tests = [(k + suffix, "base") for k in models for suffix in ["", "_duel"]] + [
                ("full", "wrong"),
                ("full_duel", "wrong_duel"),
                ("full", "plain"),
                ("full_duel", "plain_duel"),
            ]
            tests.extend([(k, "base") for k in ["max", "small", "soft", "mild", "sharp"]])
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
    if priority is not None or clock is not None:
        return
    pd.DataFrame(ranking).to_csv(OUT / "worldtargetchoice16_rank.csv", index=False, float_format="%.6f")
    pd.DataFrame(choices).to_csv(OUT / "worldtargetchoice16_choices.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldtargetchoice16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldtargetchoice16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
