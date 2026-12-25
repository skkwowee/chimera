"""Do contacts and view direction predict C4 recovery? Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldinertia16 import OFF, hits
from worldmargin16 import main as run
from worldpicker16 import inputs


def main(routes=None, prefix="worldpickview16", matched=False):
    rows = []
    calls = []
    t = core()
    assert OFF[-4] == -16 and not t["miss"][:, -4].any()

    def plant(
        split,
        meta,
        g,
        use,
        w,
        fold,
        prob,
        target,
        goal,
        y,
        winner,
        context,
        extra,
        paths,
        parts,
        focus,
        delay,
        tick,
        sets,
        live,
        carrier,
        now,
        u,
        s,
        v,
        wall,
        ready,
        aim,
        d,
        r,
    ):
        e, picked, wait, known, mask, ix, a, b, gap, reach, peer, hp, base, before, full, swap, z = inputs(
            t, d, r, tick, live, now, context, use, g
        )
        if routes is not None:
            designs, joint, tests = routes(t, d.iloc[r], live, now, e, peer, full, a, b, mask)
        else:
            eye = now[:, :, :3].copy()
            eye[:, :, 2] += 64 - 18 * now[:, :, 11]
            body = now[:, :, :3].copy()
            body[:, :, 2] += 45 - 14 * now[:, :, 11]
            fog = obscured(
                clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25)), u, eye[u, s], body[u, v]
            )
            cue, _ = signals(d, t, r)
            dmg = hits(d, r, t, u, s, v)
            near = np.exp(-np.linalg.norm(eye[u, s] - eye[u, v], axis=1) / 850)

            def strongest(slot, *values):
                out = np.zeros((*live.shape, len(values)))
                np.maximum.at(out, (u, slot), np.stack(values, 1))
                return out

            def contact(ok):
                return np.concatenate([strongest(s, ok, aim * ok), strongest(v, ok, aim * ok)], 2)

            clear = wall[:, 2] & ~fog & ready
            sight = np.concatenate([contact(clear), strongest(s, ~ready)], 2)
            dry = contact(wall[:, 2])
            sound = np.concatenate(
                [cue, strongest(v, near * cue[u, s, 0], near * cue[u, s, 1], dmg / 100), strongest(s, dmg / 100)], 2
            )

            def facing(yaw):
                angle = np.deg2rad(yaw)
                look = np.stack([np.cos(angle), np.sin(angle)], 2)
                cos = (look * gap[:, :, :2]).sum(2) / np.linalg.norm(gap[:, :, :2], axis=2).clip(1)
                return np.stack([cos, cos * reach], 2)

            view = facing(now[:, :, 3])
            old = facing(t["x"][:, -1, :, 3])
            cues = np.concatenate([sight, sound], 2)
            joint = np.concatenate([cues, view], 2)
            designs = {
                "survival": full,
                "dry": np.c_[full, dry[a, b]],
                "sight": np.c_[full, sight[a, b]],
                "sound": np.c_[full, sound[a, b]],
                "contact": np.c_[full, cues[a, b]],
                "old": np.c_[full, old[a, b]],
                "view": np.c_[full, view[a, b]],
                "joint": np.c_[full, joint[a, b]],
                "peer": np.c_[full, joint[a, peer[a, b]]],
            }
            tests = [(key, "survival") for key in designs if key != "survival"] + [
                ("sight", "dry"),
                ("view", "old"),
                ("joint", "peer"),
                ("joint", "view"),
            ]
        prices = {"site": ((winner - y) ** 2)[:, None]}
        # Both winner heads see the same aggregate exposures and casualty forecasts.
        pooled = (joint[:, :5] * reach[:, :5, None]).sum(1)
        features = np.c_[context, known[:, None] * np.c_[z[:, context.shape[1] :], pooled]]
        k = features.shape[1]
        design = np.c_[features, extra[ix, target]]
        j = design.shape[1]
        attrs = np.stack([np.ones_like(hp), hp, reach[:, :5]], 2)
        for horizon in [2, 5]:
            truth = picked & (wait <= horizon)[:, None]
            losses = {}
            for name, x in designs.items():
                train = np.c_[x, extra[a, target[a], :3], sets[target[a], b]]
                co = fit(train, truth[a, b], a, w * known, True, pen=24)[fold]
                cut = x.shape[1]
                eta = (
                    (x * co[a, :cut]).sum(1)[:, None]
                    + np.einsum("npf,nf->np", extra[a, :, :3], co[a, cut : cut + 3])
                    + sets[:, b].T * co[a, -1, None]
                )
                rates = np.zeros((*prob.shape, 5))
                rates[a, :, b] = np.exp(eta)
                path = rates / (1 + rates.sum(2, keepdims=True))
                q = (path * prob[:, :, None]).sum(1)
                assert np.isfinite(q).all() and (q.sum(1) <= 1 + 1e-8).all()
                err = q - truth
                losses[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2]
                limits = [(None, 0.35), (None, 0.5)]
                if matched:
                    peaks = pd.Series(q[mask].max(1)).groupby(g[mask]).max().sort_values(ascending=False).to_numpy()
                    limits = [(rate, peaks[round(rate * len(peaks)) - 1]) for rate in [0.1, 0.2]]
                for rate, cutoff in limits:
                    cand = np.flatnonzero(mask & (q.max(1) >= cutoff))
                    seq = cand[np.argsort(tick[cand], kind="stable")]
                    _, pick = np.unique(g[seq], return_index=True)
                    sel = seq[pick]
                    if matched:
                        assert len(sel) == round(rate * len(peaks))
                    good = sel[truth[sel, q[sel].argmax(1)]]
                    calls.append(
                        dict(
                            split=split,
                            horizon=horizon,
                            model=name,
                            threshold=cutoff,
                            **({"coverage": rate} if matched else {}),
                            rounds=len(np.unique(g[mask])),
                            calls=len(sel),
                            expected=q[sel].max(1).sum(),
                            hits=len(good),
                            errors=len(sel) - len(good),
                            wrong_player=truth[sel].sum() - len(good),
                            median_s=np.median(wait[good]) if len(good) else np.nan,
                            one_s=(wait[good] >= 1).sum(),
                        )
                    )
                if name == "joint":
                    observed = np.einsum("ni,nif->nf", truth, attrs) * known[:, None]
                    for key in ["direct", f"pickup{horizon}"]:
                        mat = design if key == "direct" else np.c_[design, observed]
                        beta = fit(mat, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
                        raw = (features * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, beta[:, k:j])
                        value = expit(raw)
                        if key != "direct":
                            shift = np.einsum("nif,nf->ni", attrs, beta[:, j:])
                            gain = expit(raw[:, :, None] + shift[:, None]) - value[:, :, None]
                            value += known[:, None] * (gain * path).sum(2)
                        prices[key] = (((value * prob).sum(1) - y) ** 2)[:, None]
            compare(rows, meta, g, mask, 16, f"within{horizon}", split, losses, tests, ["retriever", "pickup"])
        for scope, eligible in [("ground", mask), ("all", use)]:
            compare(
                rows,
                meta,
                g,
                eligible,
                16,
                scope,
                split,
                prices,
                [("pickup2", "direct"), ("pickup5", "direct"), ("direct", "site"), ("pickup5", "site")],
                ["winner"],
            )
        print(split, flush=True)

    run(plant)
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / f"{prefix}_calls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
