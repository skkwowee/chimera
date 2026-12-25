"""Predict the first new damage pair after a kill. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldrotategate16 import main as run


def targets(d, r, t, u, s, v, rev, allowed=None):
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    times = np.full((len(r), 10, 10), 999)
    past = np.zeros_like(times, bool)
    for k, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - t["tick"][k] - 16
        hit = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        pre = hit & (dt > -32) & (dt <= 0)
        past[k, a[pre], b[pre]] = True
        post = hit & (dt > 0) & (dt <= 112)
        np.minimum.at(times[k], (a[post], b[post]), dt[post])
    seen = past[u, s, v]
    use = ~(seen | seen[rev])
    if allowed is not None:
        use &= allowed
    dt = times[u, s, v]
    earliest = np.full(len(r), 999)
    np.minimum.at(earliest, u[use], dt[use])
    first = use & (dt == earliest[u]) & (dt < 999)
    first &= np.bincount(u, first, minlength=len(r))[u] == 1
    return use, first, earliest


def main(project=None, prefix="worldnewhit16", direction=False, factor=None, audit=None, coupling=None):
    rows = []
    calls = []
    t = core()

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        ix = np.arange(n)

        def total(z):
            return np.bincount(u, z, minlength=n)

        cue, _ = signals(d, t, r)

        def line(k, state):
            eye = state[:, :, :3].copy()
            eye[:, :, 2] += 64 - 18 * state[:, :, 11]
            body = state[:, :, :3].copy()
            body[:, :, 2] += 45 - 14 * state[:, :, 11]
            fog = obscured(
                clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + k / 8)), u, eye[u, s], body[u, v]
            )
            return wall[:, k] & ~fog

        before = line(0, old)
        current = line(2, now)
        allowed = None if project is None else ~(current | current[rev])
        quiet, label, lead = targets(d, r, t, u, s, v, rev, allowed)
        clocks, h = np.unique(u[quiet], return_inverse=True)
        anyhit = total(label) > 0
        live = now[:, :, 5] > 0
        peer = rotate(live)
        index = np.full((n, 10, 10), -1)
        index[u, s, v] = np.arange(len(u))
        other = index[u, s, peer[u, v]]
        assert (other >= 0).all()
        gap = now[u, v, :3] - now[u, s, :3]
        dist = np.linalg.norm(gap, axis=1).clip(1)
        near = np.exp(-dist / 650)
        vel = now[u, s, :3] - old[u, s, :3]
        forward = (vel * gap).sum(1) / dist
        lateral = np.linalg.norm(vel - gap * forward[:, None] / dist[:, None], axis=1)

        def both(x):
            return np.c_[x, x[rev]]

        base = np.c_[
            np.ones(len(u)),
            both(np.c_[s < 5, near, aim, now[u, s, 5] / 100, now[u, s, 8] > 0, now[u, s, 9], ready, s == opener[u]]),
        ]
        sight = both(np.c_[current, current * aim])
        move = both(np.c_[forward / 65, lateral / 65, near * forward / 65])
        change = both(np.c_[before, current & ~before, wall[:, 2] & ~current])
        gun = both(np.c_[cue[u, s, 0], cue[u, s, 0] * near])
        step = both(np.c_[cue[u, s, 1], cue[u, s, 1] * near])
        joint = np.c_[sight, change, move, gun, step]
        designs = {
            "base": base,
            "view": np.c_[base, sight],
            "motion": np.c_[base, sight, move],
            "change": np.c_[base, sight, move, change],
            "gun": np.c_[base, sight, move, change, gun],
            "full": np.c_[base, joint],
            "other": np.c_[base, joint[other]],
            "nosight": np.c_[base, move, gun, step],
        }

        if project is not None:
            designs, tests = project(
                d.iloc[r].reset_index(drop=True), t, old, now, u, s, v, rev, quiet, peer, aim, designs["full"]
            )
        else:
            tests = [("full", key) for key in designs if key != "full"] + [
                ("gun", "change"),
                ("change", "motion"),
                ("motion", "view"),
                ("view", "base"),
            ]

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
            mask = use & (total(quiet) > 0)
            scores = {}
            conditional = {}
            unordered = {}
            sign = np.where(s < 5, 1.0, -1.0)
            actual = total(label * sign)
            # Winner refit conditions on first damage side in addition to casualty set.
            # At inference the two distributions are integrated independently.
            observed = np.c_[actual > 0, actual < 0]
            mat = np.c_[context, extra[ix, target], observed]
            beta = fit(mat, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            k = context.shape[1]
            raw = (context * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, beta[:, k:-2])
            prior = expit(raw)
            basewin = (prior * prob).sum(1)
            gain = np.stack([((expit(raw + beta[:, [col]]) - prior) * prob).sum(1) for col in [-2, -1]], 1)

            def predict(x):
                co = np.vstack(
                    [
                        fit(x[quiet], label[quiet], h, w[start : start + 5, clocks], True, pen=32)
                        for start in range(0, len(w), 5)
                    ]
                )
                z = np.exp((x * co[fold[u]]).sum(1)) * quiet
                pred = z / (1 + total(z)[u])
                return pred

            if coupling is not None:
                return coupling(
                    split,
                    meta,
                    g,
                    mask,
                    w,
                    fold,
                    designs["full"],
                    predict,
                    u,
                    s,
                    v,
                    quiet,
                    label,
                    clocks,
                    h,
                    sets,
                    peer,
                    prob,
                    context,
                    extra,
                    target,
                    y,
                    winner,
                    observed,
                    basewin,
                    gain,
                )
            if audit is not None:
                return audit(
                    split, meta, g, mask, w, fold, designs["full"], predict, u, quiet, label, lead, t["tick"], clocks, h
                )
            if factor is None:
                predictions = ((name, predict(x)) for name, x in designs.items())
                comparisons = tests
            else:
                predictions, comparisons = factor(designs["full"], predict, u, s, rev, quiet, label, total, w, fold)
            for name, pred in predictions:
                mass = total(pred)
                team = np.c_[total(pred * (sign > 0)), total(pred * (sign < 0))]
                win = basewin + (gain * team).sum(1)
                scores[name] = np.c_[
                    total((pred - label) ** 2) + (mass - anyhit) ** 2,
                    (mass - anyhit) ** 2,
                    ((team - observed) ** 2).sum(1) + (mass - anyhit) ** 2,
                    (win - y) ** 2,
                ]
                if factor is not None:
                    err = pred + pred[rev] - (label | label[rev])
                    unordered[name] = (total(err**2) / 2 + (mass - anyhit) ** 2)[:, None]
                if direction:
                    fraction = pred / (pred + pred[rev]).clip(1e-15)
                    conditional[name] = total(label * (1 - fraction) ** 2)[:, None]
                cand = np.flatnonzero(mask[u] & quiet)
                order = cand[np.argsort(-pred[cand], kind="stable")]
                _, sel = np.unique(u[order], return_index=True)
                best = order[sel]
                peaks = pd.Series(pred[best]).groupby(g[u[best]]).max().sort_values(ascending=False).to_numpy()
                for fraction in [0.1, 0.2]:
                    budget = round(len(peaks) * fraction)
                    threshold = peaks[budget - 1]
                    chosen = best[pred[best] >= threshold]
                    seq = chosen[np.argsort(t["tick"][u[chosen]], kind="stable")]
                    _, idx = np.unique(g[u[seq]], return_index=True)
                    a = seq[idx]
                    assert len(a) == budget
                    good = a[label[a]]
                    seconds = lead[u[good]] / 64
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            coverage=fraction,
                            threshold=threshold,
                            rounds=len(peaks),
                            calls=len(a),
                            hits=len(good),
                            expected=pred[a].sum(),
                            errors=len(a) - len(good),
                            wrong_pair=anyhit[u[a]].sum() - len(good),
                            median_s=np.median(seconds),
                            half_s=(seconds >= 0.5).sum(),
                            one_s=(seconds >= 1).sum(),
                        )
                    )
            compare(
                rows, meta, g, mask, 16, "quiet", split, scores, comparisons, ["pair", "occurrence", "side", "winner"]
            )
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                "round",
                split,
                {"full": scores["full"][:, 3:], "site": ((winner - y) ** 2)[:, None]},
                [("full", "site")],
                ["winner"],
            )
            if factor is not None:
                compare(rows, meta, g, mask, 16, "unordered", split, unordered, comparisons, ["duel"])
            if direction:
                compare(rows, meta, g, mask & anyhit, 16, "given_pair", split, conditional, comparisons, ["direction"])
            print(split, mask.sum(), anyhit[mask].sum(), flush=True)

        return score

    run(chain=chain)
    if audit is not None or coupling is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / f"{prefix}_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
