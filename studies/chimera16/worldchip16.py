"""Forecast gun damage retained by survivors, development reads only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldrotategate16 import main as run


def main(budget=None):
    rows = []
    audits = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        t = core()
        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            log = f["events"]
        hp = now[:, :, 5].clip(0, 100)
        live = old[:, :, 5] > 0
        amount = np.zeros_like(hp, dtype=float)
        tick = np.full(hp.shape, 999)
        died = np.zeros_like(live)
        trades = np.zeros((n, 4), bool)
        for k, key in enumerate(keys):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, stamp, a, b, gun, kind, dmg = log[lo:hi].T
            delta = stamp - t["tick"][k]
            window = (delta > 16) & (delta <= 128) & (b >= 0)
            died[k, b[window & (kind == 1)]] = True
            hit = window & (a >= 0) & (a // 5 != b // 5) & (kind == 0) & (gun == 1) & (dmg > 0)
            np.add.at(amount[k], b[hit], dmg[hit])
            np.minimum.at(tick[k], b[hit], delta[hit])
        amount = np.minimum(amount, hp) * (~died)
        pair = first[i] & second[j] & (s[i] == v[j])
        for l, h in zip(i[pair], j[pair], strict=True):
            k = u[l]
            lo, hi = np.searchsorted(log[:, 0], [keys[k], keys[k] + 1])
            _, stamp, a, b, gun, kind, dmg = log[lo:hi].T
            delta = stamp - t["tick"][k]
            early = (
                (delta > dt[l])
                & (delta < dt[h])
                & (b == s[l])
                & (a >= 0)
                & (a // 5 != b // 5)
                & (kind == 0)
                & (gun == 1)
                & (dmg > 0)
            )
            actors = np.unique(a[early & (delta == delta[early].min(initial=999))])
            trades[k] = [True, early.any(), len(actors) == 1 and actors[0] == s[h], len(actors) > 1]
        cue, _ = signals(d, t, r)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        fog = obscured(
            clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25)), u, eye[u, s], body[u, v]
        )
        visible = ready & wall[:, 2] & ~fog
        near = np.exp(-np.linalg.norm(now[u, s, :3] - now[u, v, :3], axis=1) / 600)
        shot, sound = cue[u, s].T

        def pool(z):
            a = np.zeros((n, 10, z.shape[1]))
            np.maximum.at(a, (u, v), z)
            return a

        base = pool(np.c_[np.ones(len(u)), hp[u, v] / 100, now[u, v, 6] / 100, cue[u, v], near])
        motion = np.linalg.norm(now[u, v, :3] - old[u, v, :3], axis=1) / 80
        local = pool(
            np.c_[
                aim, visible, visible * aim, visible * near, shot * aim, sound * near, visible * shot, aim[rev], motion
            ]
        )
        # Saturation and crossfire, using only pose and emissions through the read.
        threat = visible * aim
        count = np.zeros((n, 10))
        np.add.at(count, (u, v), threat)
        interaction = pool(
            np.c_[
                threat * aim[rev],
                threat * shot,
                threat * near,
                threat * motion,
                visible * aim**2,
                shot * near,
                shot * aim[rev],
            ]
        )
        cross = np.concatenate([base, local, interaction, local * hp[:, :, None] / 100, count[:, :, None]], 2)
        ix = np.arange(n)
        peer = rotate(live)
        full = np.concatenate([base, local], 2)
        side = np.where(np.arange(10) < 5, -1.0, 1.0)
        truth = amount / 100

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
            if budget is not None:
                return budget(
                    split,
                    meta,
                    g,
                    use,
                    w,
                    fold,
                    prob,
                    target,
                    y,
                    winner,
                    extra,
                    context,
                    dist,
                    sets,
                    live,
                    hp,
                    truth,
                    full,
                    side,
                    old[:, :, 15],
                )
            at = live & ~sets[target]
            assert not ((amount > 0) & ~at & use[:, None]).any()
            h, k = np.where(at)
            safe = 1 - prob @ sets
            a, b = np.where(live)
            scores = {}
            values = {"site": ((winner - y) ** 2)[:, None]}
            signed = truth @ side
            aug = np.c_[context, extra[ix, target], signed]
            co = fit(aug, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            cut = context.shape[1]
            raw = (context * co[:, :cut]).sum(1)[:, None] + (extra * co[:, None, cut:-1]).sum(2)

            def value(chip):
                win = (prob * expit(raw + chip * co[:, [-1]])).sum(1)
                return ((win - y) ** 2)[:, None]

            values["zero"] = value(0)
            direct = np.c_[context, extra[:, 0], np.einsum("npf,p->nf", full, side)]
            c = fit(direct, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            values["direct"] = ((expit((direct * c).sum(1)) - y) ** 2)[:, None]
            for name, x in {
                "full": full,
                "distance": base,
                "peer": np.concatenate([base, local[ix[:, None], peer]], 2),
                "static": full[:, :, :-1],
                "cross": cross,
                "regular": full,
                "strong": full,
            }.items():
                penalty = {"regular": 256, "strong": 1024}.get(name, 32)

                def predict(label, x=x, pen=penalty):
                    beta = fit(x[h, k], label[h, k], np.arange(len(h)), w[:, h], True, pen=pen)
                    pr = np.zeros_like(truth)
                    pr[a, b] = expit((x[a, b] * beta[fold[a]]).sum(1))
                    return pr

                risk = predict(truth > 0) * safe
                portion = predict(amount / np.maximum(hp, 1)) * hp / 100
                estimate = portion * safe
                scores[name] = np.c_[
                    ((risk - (truth > 0)) ** 2).sum(1),
                    ((estimate - truth) ** 2).sum(1),
                    (estimate @ side - signed) ** 2,
                ]
                path = (portion * side) @ (~sets).T
                np.testing.assert_allclose((path * prob).sum(1), estimate @ side, atol=1e-8)
                values[name] = value(path)
                pick = risk.argmax(1)
                for threshold in [0.1, 0.2, 0.35]:
                    flag = use & (risk.max(1) >= threshold)
                    hit = flag & (truth[ix, pick] > 0)
                    lead = (tick[ix, pick][hit] - 16) / 64
                    audits.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=threshold,
                            reads=use.sum(),
                            trades=trades[use, 0].sum(),
                            early=trades[use, 1].sum(),
                            same=trades[use, 2].sum(),
                            ties=trades[use, 3].sum(),
                            events=(truth[use] > 0).any(1).sum(),
                            calls=flag.sum(),
                            hits=hit.sum(),
                            errors=(flag & ~hit).sum(),
                            expected=risk.max(1)[flag].sum(),
                            median_s=np.median(lead) if hit.any() else np.nan,
                            half_s=(lead >= 0.5).sum(),
                        )
                    )
            pairs = [("full", k) for k in ["distance", "peer", "static", "cross", "regular", "strong"]]
            compare(rows, meta, g, use, 16, "survivors", split, scores, pairs, ["hurt", "amount", "balance"])
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "round",
                split,
                values,
                pairs + [("full", k) for k in ["site", "zero", "direct"]],
                ["winner"],
            )
            print(split, flush=True)

        return score

    run(chain=chain)
    if budget is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldchip16.csv", index=False, float_format="%.10f")
    pd.DataFrame(audits).to_csv(OUT / "worldchip16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
