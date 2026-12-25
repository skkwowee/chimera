"""Model which opponent damages the first killer before the kill. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldproject16 import project
from worldrotategate16 import main as run


def main(study=None):
    rows = []
    alerts = []
    windows = []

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
        shot, steps = cue[u, s].T
        current = active & wall[:, 2]
        future = active & rays[:, 1]
        near = np.exp(-np.linalg.norm(now[u, s, :3] - now[u, v, :3], axis=1) / 600)
        local = np.c_[aim, current, current * aim, future * aim, near, shot, steps, shot * aim, now[u, s, 5] / 100]

        # Other opponents can cover the victim by putting pressure on the killer.
        def support(z):
            return np.bincount(10 * u + s, z[rev], minlength=10 * n)[10 * u + s] - z[rev]

        cover = np.column_stack([support(z) for z in local.T])
        peer = rotate(old[:, :, 5] > 0)
        idx = np.full((n, 10, 10), -1)
        idx[u, s, v] = np.arange(len(u))
        wrong = idx[u, peer[u, s], v]
        assert (wrong >= 0).all()
        common = np.c_[np.ones(len(u)), local, local[rev]]
        designs = {"actor": np.c_[common, cover], "wrong": np.c_[common, cover[wrong]], "duel": common}
        designs.update(
            roster=np.c_[common, cover[:, [5, 6, 8]]],
            proximity=np.c_[common, cover[:, [4, 5, 6, 8]]],
            geometry=np.c_[common, cover[:, [0, 1, 2, 3, 4, 8]]],
            static=np.c_[common, cover[:, [0, 1, 2, 4, 5, 6, 7, 8]]],
        )
        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            events = f["events"]
        kill_tick = np.full(n, 999)
        kill_tick[u[first]] = dt[first]
        kill_actor = np.full(n, -1)
        kill_actor[u[first]] = s[first]
        kill_victim = np.full(n, -1)
        kill_victim[u[first]] = v[first]
        answer_tick = np.full(n, 999)
        hit = np.full((n, 10, 10), 999)
        for h0, key in enumerate(keys):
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
            answer = legal & (delta > kill_tick[h0]) & (dst == kill_actor[h0]) & (src != kill_victim[h0])
            if answer.any():
                answer_tick[h0] = delta[answer].min()
            np.minimum.at(hit[h0], (src[legal], dst[legal]), delta[legal])
        received = hit[u, v, s]
        before = (received < dt) & first
        # A teammate hitting before the kill takes precedence over victim damage.
        witness = np.full((n, 10, 10), 999)
        witness[u, s, v] = np.where(first, 999, received)
        helper = first & (witness.min(2)[u, s] < dt)
        victim = before & ~helper
        obs = np.flatnonzero(first)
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

        if study is not None:
            score_answer = study(
                keys,
                events,
                t,
                kill_tick,
                kill_actor,
                kill_victim,
                answer_tick,
                first,
                u,
                s,
                v,
                i,
                j,
                local,
                common,
                cover,
                old,
                now,
                sets,
                lookup,
                second,
                dt,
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
            # Conditional probabilities of an earlier hit by a teammate, victim or neither.
            risks = {}
            sub = {}
            later = {}
            post = first & (answer_tick[u] <= 128)
            post_scores = {}
            later_sub = {}
            lethal = first & (traded[u] > 0)
            assert not (use[u] & lethal & ~post).any()
            reply_scores = {}
            nonlethal_scores = {}
            truth = np.c_[helper, victim, first & ~(helper | victim)]
            for name, x in designs.items():

                def binary(label, mask, x=x):
                    ids = obs[mask[obs]]
                    co = fit(x[ids], label[ids], np.arange(len(ids)), w[:, u[ids]], True, pen=32)
                    return expit((x * co[fold[u]]).sum(1))

                ph = binary(helper, first)
                pv = binary(victim, ~helper)
                later[name] = binary(post, first)
                reply_scores[name] = binary(lethal, post)
                nonlethal_scores[name] = binary(post & ~lethal, first)
                risks[name] = np.c_[ph, (1 - ph) * pv, (1 - ph) * (1 - pv)]
            wt = w[:, u[obs]]
            risks["prior"] = (wt @ truth[obs] / wt.sum(1)[:, None])[fold[u]]
            later["prior"] = ((wt @ post[obs]) / wt.sum(1))[fold[u]]
            if study is not None:
                return score_answer(split, meta, g, use, w, fold, p, rate, later["actor"], y, winner, forecast, extra)
            effects = np.c_[np.ones(len(i)), reply, s[i] == s[j]]
            features = np.c_[
                edge[j[train]], effects[train] * helper[i[train], None], effects[train] * victim[i[train], None]
            ]
            coef = np.vstack(
                [fit(features, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
            )
            raw = (edge * coef[fold[u], :-6]).sum(1)[j]
            odds = []
            for k in range(3):
                val = raw.copy()
                if k < 2:
                    for col in range(3):
                        val += effects[:, col] * coef[fold[u[i]], -6 + 3 * k + col]
                odds.append(np.exp(val))
            scale = np.stack([1 / (1 + np.bincount(i, z, minlength=len(p))) for z in odds], 1)
            for name, pr in risks.items():
                np.testing.assert_allclose(pr.sum(1), 1)
                sub[name] = np.column_stack([total(first * (pr[:, k] - truth[:, k]) ** 2) for k in range(3)])
                stop = pr * scale
                blended = sum(stop[i, k] * odds[k] for k in range(3)) / stop.sum(1)[i]
                np.testing.assert_allclose(1 / (1 + np.bincount(i, blended, minlength=len(p))), stop.sum(1))
                evaluate(name, p, blended)
            # Predict subsequent damage to the first killer, including a lethal answer.
            design = np.c_[edge[j[train]], effects[train] * (post[i[train], None] * 2.0 - 1.0)]
            beta = np.vstack(
                [fit(design, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
            )
            raw = (edge * beta[fold[u], :-3]).sum(1)[j]
            shift = np.zeros_like(raw)
            for col in range(3):
                shift += effects[:, col] * beta[fold[u[i]], col - 3]
            odds = [np.exp(raw + shift), np.exp(raw - shift)]
            scales = [1 / (1 + np.bincount(i, z, minlength=len(p))) for z in odds]
            for name, pr in later.items():
                confidence = total(p * pr)
                later_sub[name] = total(first * (pr - post) ** 2)[:, None]
                post_scores[name] = np.c_[
                    (confidence - total(post)) ** 2,
                    total((p * pr - post) ** 2) + (confidence - total(post)) ** 2,
                    (total(p * risks[name][:, 0]) - total(helper)) ** 2,
                ]
                l = pr * scales[0]
                right = (1 - pr) * scales[1]
                blend = (l[i] * odds[0] + right[i] * odds[1]) / (l + right)[i]
                evaluate("post_" + name, p, blend)
                for cutoff in [0.05, 0.1, 0.2, 0.35]:
                    flag = use & (confidence >= cutoff)
                    good = flag & (answer_tick <= 128)
                    times = answer_tick[good] - 16
                    windows.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            first=first[use[u]].sum(),
                            before=helper[use[u]].sum(),
                            victim_only=victim[use[u]].sum(),
                            events=(use & (answer_tick <= 128)).sum(),
                            calls=flag.sum(),
                            expected=confidence[flag].sum(),
                            hits=good.sum(),
                            errors=(flag & ~good).sum(),
                            median_s=np.median(times) / 64 if len(times) else np.nan,
                            half_s=(times >= 32).sum(),
                        )
                    )
            # If no opposing gun damage follows, the next opposing gun kill cannot
            # be a reply. Remove those edges from the conditional training denominator.
            possible = train & (~reply | post[i])
            hh, gg = np.unique(i[possible], return_inverse=True)
            xx = np.c_[edge[j[possible]], effects[possible, :2] * post[i[possible], None]]
            constrained = np.vstack(
                [fit(xx, second[j[possible]], gg, w[l : l + 6, u[hh]], True, pen=32) for l in range(0, len(w), 6)]
            )
            no = (edge * constrained[fold[u], :-2]).sum(1)[j]
            yes = no + constrained[fold[u[i]], -2] + reply * constrained[fold[u[i]], -1]
            rr0 = np.exp(no) * (~reply)
            rr1 = np.exp(yes)
            assert not (rr0[reply] > 0).any()
            for key in ("actor", "duel", "wrong", "proximity"):
                a0 = (1 - later[key]) / (1 + np.bincount(i, rr0, minlength=len(p)))
                a1 = later[key] / (1 + np.bincount(i, rr1, minlength=len(p)))
                blend = (a0[i] * rr0 + a1[i] * rr1) / (a0 + a1)[i]
                np.testing.assert_allclose(1 / (1 + np.bincount(i, blend, minlength=len(p))), a0 + a1)
                evaluate("legal_" + key, p, blend)
            pairs = [("actor", k) for k in ["prior", "wrong", "duel", "roster", "proximity", "geometry", "static"]]
            reply_pred = {}
            for key, conversion in reply_scores.items():
                q = total(p * later[key] * conversion)
                reply_pred[key] = np.c_[
                    (q - traded) ** 2, (total(p * nonlethal_scores[key]) - total(post & ~lethal)) ** 2
                ]
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "answered",
                split,
                reply_pred,
                [("actor", k) for k in reply_pred if k != "actor"],
                ["reply", "other_damage"],
            )
            compare(rows, meta, g, use, 16, "forecast", split, post_scores, pairs, ["after", "after_pair", "before"])
            compare(rows, meta, g, use & (total(first) > 0), 16, "given_first", split, later_sub, pairs, ["after"])
            print("counts", split, truth[use[u]].sum(0), flush=True)
            compare(
                rows,
                meta,
                g,
                use & (total(first) > 0),
                16,
                "given_first",
                split,
                sub,
                [("actor", k) for k in ["prior", "wrong", "duel"]],
                ["helper", "victim", "neither"],
            )
            tests = [("actor", k) for k in ["base", "wrong", "duel", "prior"]]
            tests.extend([("post_actor", k) for k in ["base", "actor", "post_wrong", "post_duel", "post_prior"]])
            tests.extend(
                [("legal_actor", k) for k in ["base", "post_actor", "legal_wrong", "legal_duel", "legal_proximity"]]
            )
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
    if study is not None:
        return
    pd.DataFrame(windows).to_csv(OUT / "worldreturn16_damage.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldreturn16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldreturn16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
