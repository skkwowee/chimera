"""Offline spectator camera switches before a predicted pair's first damage.

At each quiet projected pair (i,j), either side can have a living teammate
k who encounters j before i does. Consider k only if i lacks sampled
potential sight of j over the last two seconds. Each original lane gets
at most one switch, decided at cutoff. Reuse the original first call per
round at its original time. Never condition the switch on a future miss.

Damage means either direction of firearm damage within three seconds.
Potential sight uses five samples including cutoff. Step access interpolates
listener positions at the last recorded step in each of four half-second
bins and checks the event radius. Neither proxy measures perception, intent
or communication. A switched encounter can already be in progress.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplanehold16 import transfer
from gaplanes16 import calls
from history16 import DEST, OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def candidates(h, r, left, right):
    with np.load(OUT / "pastview-local.npz") as data:
        view = data["possible"][:, -5:]
        smoke, flash = data["smoke"][:, -1], data["flash"][:, -1]
    x = h[:, -1]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    lane, k = np.where(live[r] & (np.arange(10) != left[:, None]) & (np.arange(10) != right[:, None]))
    i = np.where(side[k] == 0, left[lane], right[lane])
    j = np.where(side[k] == 0, right[lane], left[lane])
    keep = ~view[r[lane], :, i, j].any(1)
    lane, i, j, k = [v[keep] for v in (lane, i, j, k)]
    u = r[lane]
    assert np.all((i != k) & (side[i] == side[k]) & (side[j] != side[k]))
    eye = view[u, -1, k, j]
    prior = view[u, :-1, k, j].any(1)
    with np.load(OUT / "demosound-local.npz") as data:
        steps = data["events"][:, -4:, :, 1]
        available = data["available"][u]

    def access(listener):
        inside = np.zeros(len(u), bool)
        for t in range(4):
            event = steps[u, t, j]
            lag = event[:, 1, None] / 32
            pos = lag * h[u, t - 5, listener, :3] + (1 - lag) * h[u, t - 4, listener, :3]
            dist = np.linalg.norm(event[:, 3:] - pos, axis=1)
            inside |= (event[:, 0] > 0) & (event[:, 2] > 0) & (dist <= event[:, 2])
        return inside

    seen_step, own_step = access(k), access(i)
    near = np.linalg.norm(x[u, k, :3] - x[u, j, :3], axis=1)
    gap = np.linalg.norm(x[u, k, :3] - x[u, i, :3], axis=1)
    speed = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=2).clip(max=125)
    aim = np.exp(-degrees(x) / 15)
    align = aim[u, k, j]
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[u, -1, k, j].any(1)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    approach = grid[u, k * 5 + j % 5, 0].mean((2, 3))
    fire = np.load(OUT / "fireclock-local.npz")["counts"][u, :, k]
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    recent = contact[u, j, k] | contact[u, k, j]
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[u, -1, k].T
    ready = (item >= 4) & (ammo > 0) & (reload == 0)
    motion = np.c_[near, np.exp(-near / 800), gap, speed[u, k], speed[u, j], speed[u, i], side[k]]
    geometry = np.c_[
        motion,
        align,
        aim[u, j, k],
        ready,
        wall,
        approach,
        flash[u, k],
        smoke[u, k, j],
        fire.sum(1),
        recent,
        available,
        steps[u, :, j, 0].sum(1),
        own_step,
    ]
    cues = np.c_[eye, prior, seen_step]
    # Cycle candidate identities while preserving team and opponent. A lone
    # candidate has no same-side peer, so their cue stays unchanged.
    group = 2 * lane + side[k]
    _, start, index, count = np.unique(group, return_index=True, return_inverse=True, return_counts=True)
    peer = start[index] + (np.arange(len(k)) - start[index] + 1) % count[index]
    assert (j[peer] == j).all() and (lane[peer] == lane).all()
    fields = dict(
        distance=motion,
        geometry=geometry,
        vision=np.c_[geometry, eye, prior],
        step=np.c_[geometry, seen_step],
        both=np.c_[geometry, cues],
        rotated=np.c_[geometry, cues[peer]],
    )
    masks = dict(
        eye=eye,
        quiet_eye=eye & ~recent & (fire[:, -1] == 0),
        prior=prior & ~eye,
        step=seen_step & ~own_step & ~eye & ~prior,
    )
    return lane, k, j, near, align, masks, fields


def first_choice(lane, size, score, eligible):
    use = np.flatnonzero(eligible)
    order = use[np.argsort(-score[use], kind="stable")]
    chosen, idx = np.unique(lane[order], return_index=True)
    result = np.full(size, -1)
    result[chosen] = order[idx]
    return result


def eye_switch(a, b, lane, ally, opponent, align, eye):
    """Choose by current potential sight then aim, breaking ties by lowest ally slot.

    Supply candidates() outputs before looking at any damage or future action.
    Preserve the original T-then-CT order even when the ally is on CT.
    """
    selected = first_choice(lane, len(a), align, eye)
    active = selected >= 0
    use = selected[active]
    new_a, new_b = a.copy(), b.copy()
    new_a[active] = np.minimum(ally[use], opponent[use])
    new_b[active] = np.maximum(ally[use], opponent[use])
    np.testing.assert_array_equal((new_a != a) ^ (new_b != b), active)
    assert (new_a < 5).all() and (new_b >= 5).all()
    return new_a, new_b, selected


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])

    def read(split):
        with np.load(OUT / f"gaplanehold-{split}-local.npz") as cache:
            return tuple(cache[k][cache["quiet"]] for k in ("r", "i", "j", "both"))

    main_data, extra = read("maps"), read("extra")
    r, a, b = [np.r_[x, z] for x, z in zip(main_data[:3], extra[:3], strict=True)]
    assert (r < n).sum() == 2534 and (r[2534:] >= n).all()
    lane, k, j, near, align, masks, fields = candidates(h, r, a, b)
    new_a, new_b, selected_eye = eye_switch(a, b, lane, k, j, align, masks["eye"])
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:, :, :, 0]
    tick = np.where((gun > 0) & (gun <= 192), gun, 193)
    original = np.minimum(tick[r, a, b], tick[r, b, a])
    dealt = tick[r[lane], k, j]
    taken = tick[r[lane], j, k]
    alt = np.minimum(dealt, taken)
    before = alt < original[lane]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    time = d.seconds.to_numpy()[r]
    results = []
    for split in ("maps", "teams", "extra"):
        test = r >= n if split == "extra" else r < n
        series = pd.factorize(d.series.where(d.index >= n if split == "extra" else d.index < n).iloc[r])[0]
        groups = series.max() + 1
        boot = np.random.default_rng(16).multinomial(groups, np.ones(groups) / groups, size=5000)
        ri, ia, ib, p = read(split)
        for old, now in zip((r, a, b), (ri, ia, ib), strict=True):
            np.testing.assert_array_equal(old[test], now)
        ix = np.flatnonzero(test)[calls(rd[test], time[test], p, np.ones(len(ri), bool), 0.5)]
        assert len(ix) == dict(maps=338, teams=336, extra=477)[split]
        assert np.unique(rd[ix]).size == len(ix)
        np.savez_compressed(
            OUT / f"gaplaneally-{split}-local.npz",
            r=r[ix],
            i=a[ix],
            j=b[ix],
            alt_i=new_a[ix],
            alt_j=new_b[ix],
            switched=selected_eye[ix] >= 0,
        )
        pred = {key: np.full(len(k), np.nan) for key in fields}
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        for _, name, tr, te in partitions:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r[lane], tr), np.isin(r[lane], te)
            if not check.any():
                continue
            for key, x in fields.items():
                sc = StandardScaler()
                fit = LogisticRegression(C=0.1, max_iter=200, tol=1e-5)
                fit.fit(sc.fit_transform(x[train]), before[train])
                assert fit.n_iter_.max() < 200 and np.isnan(pred[key][check]).all()
                pred[key][check] = fit.predict_proba(sc.transform(x[check]))[:, 1]
        assert all(np.array_equal(np.isfinite(v), test[lane]) for v in pred.values())
        for scope, rows in (("quiet", np.flatnonzero(test)), ("alerts", ix)):
            idx = np.flatnonzero(np.isin(lane, rows))
            g = series[lane[idx]]
            mass = boot @ np.bincount(g, minlength=groups)
            ref = (pred["geometry"][idx] - before[idx]) ** 2
            for key, score in pred.items():
                loss = (score[idx] - before[idx]) ** 2
                by = np.bincount(g, ref - loss, minlength=groups)
                lo, hi = np.quantile((boot @ by) / mass, [0.025, 0.975])
                results.append(
                    dict(
                        split=split,
                        scope=scope,
                        kind="candidate",
                        model=key,
                        n=len(idx),
                        events=before[idx].sum(),
                        brier=loss.mean(),
                        gain=(ref - loss).mean(),
                        low=lo,
                        high=hi,
                    )
                )
            for cue, mask in masks.items():
                trigger = first_choice(lane, len(r), align, mask & test[lane])
                if cue == "eye":
                    np.testing.assert_array_equal(trigger[test], selected_eye[test])
                switch = rows[trigger[rows] >= 0]
                if not len(switch):
                    continue
                # Controls switch on exactly the same frames, but can choose
                # any eligible teammate across either side of the named pair.
                for key, score in dict(cue=None, nearest=-near, geometry=pred["geometry"]).items():
                    chosen = trigger if score is None else first_choice(lane, len(r), score, test[lane])
                    selected = chosen[switch]
                    assert (lane[selected] == switch).all()
                    revised = original.copy()
                    revised[switch] = alt[selected]
                    if cue == "eye" and key == "cue":
                        ra, aa, bb = r[rows], new_a[rows], new_b[rows]
                        np.testing.assert_array_equal(revised[rows], np.minimum(tick[ra, aa, bb], tick[ra, bb, aa]))
                    old, new = original[switch], revised[switch]
                    gain = (new <= 192).astype(int) - (old <= 192)
                    by = np.bincount(series[switch], gain, minlength=groups)
                    lo, hi = np.quantile(boot @ by, [0.025, 0.975])
                    results.append(
                        dict(
                            split=split,
                            scope=scope,
                            kind="switch",
                            cue=cue,
                            model=key,
                            n=len(rows),
                            switches=len(switch),
                            old_hits=(old <= 192).sum(),
                            new_hits=(new <= 192).sum(),
                            recovered=((old > 192) & (new <= 192)).sum(),
                            lost=((new > 192) & (old <= 192)).sum(),
                            before=(new < old).sum(),
                            ally_first=((new < old) & (dealt[selected] < taken[selected])).sum(),
                            old_timely=((old >= 64) & (old <= 192)).sum(),
                            new_timely=((new >= 64) & (new <= 192)).sum(),
                            within_quarter=(new <= 16).sum(),
                            within_half=(new <= 32).sum(),
                            switch_lead_s=np.median(new[new <= 192]) / 64 if (new <= 192).any() else np.nan,
                            total_old=(original[rows] <= 192).sum(),
                            total_new=(revised[rows] <= 192).sum(),
                            total_timely=((revised[rows] >= 64) & (revised[rows] <= 192)).sum(),
                            gain=gain.sum(),
                            low=lo,
                            high=hi,
                        )
                    )
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "gaplaneally.csv", index=False)
    print(frame.query("scope=='alerts' and model=='cue'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
