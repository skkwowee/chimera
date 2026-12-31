"""First newly mutual ray after a kill, before pair damage. Development spectator only."""

import numpy as np
import pandas as pd
from worldopenrisk16 import OUT, ROOT, degrees, load, rays
from worldpreaim16 import fit
from worldutilityid16 import fit as joint
from worldutilityid16 import rotate


def openings(*, extension=None):
    d, x, k, age, stop = load()
    end = np.zeros(len(k), int)
    for (s, demo), ix in d.groupby(["series", "demo"]).indices.items():
        with np.load(ROOT / f"{s}_{demo}.npz") as f:
            lookup = dict(zip(zip(f["r"], f["t"], f["p"], strict=True), f["remaining"], strict=True))
            end[ix] = [lookup[key] for key in zip(d.trigger_row.iloc[ix], d.trigger_tick.iloc[ix], k[ix], strict=True)]
    seen = np.zeros((len(k), 5, 5), bool)
    groups = []
    valid = np.ones(len(k), bool)
    for h, t in enumerate([0, 8, 16, 24, 32]):
        valid &= (stop > t) & ((x[:, h + 1, :, 5] > 0) == (x[:, 1, :, 5] > 0)).all(1)
        print("missing", ((stop > t) & ~valid).sum(), flush=True)
        ix = np.flatnonzero(valid)
        pose = x[ix, h + 1]
        np.testing.assert_array_equal(pose[:, :, 5] > 0, x[ix, 1, :, 5] > 0)
        wall, fog = rays(d.iloc[ix].reset_index(drop=True), pose, (age[ix] + t) / 64)
        clear = wall & ~fog & (pose[:, :, 14, None] < 0.1)
        mutual = clear[:, :5, 5:] & clear[:, 5:, :5].transpose(0, 2, 1)
        if not t:
            initial = (wall, fog, mutual)
        if t:
            j, a, b = np.where(mutual & ~seen[ix])
            groups.append((ix[j], a, b + 5, np.full(len(j), h), clear[j]))
        seen[ix] |= mutual
        print(t, mutual.sum(), flush=True)
    ix, a, b, h, clear = [np.concatenate(v) for v in zip(*groups, strict=True)]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(ix)
    keep = np.ones(n, bool)
    label = np.full(n, 2)
    wait = np.full(n, 999)
    ties = early = same = 0
    shots = np.zeros((n, 10))
    for j, o in enumerate(ix):
        key = d.trigger_row.iloc[o]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, s, v, gun, kind, hp = log[lo:hi].T
        dt = tick - d.trigger_tick.iloc[o] - h[j] * 8
        forward = (s == a[j]) & (v == b[j])
        back = (s == b[j]) & (v == a[j])
        damage = (kind == 0) & (hp > 0) & (forward | back)
        if (damage & (dt > -64) & (dt <= 0)).any():
            early += 1
            same += int((damage & (dt == 0)).any())
            keep[j] = False
            continue
        firing = (kind == 2) & (gun == 1) & (dt > -16) & (dt <= 0) & (s >= 0) & (s < 10)
        np.maximum.at(shots[j], s[firing], np.exp(dt[firing] / 8))
        future = damage & (gun == 1) & (dt > 0) & (dt <= min(64, end[o] - h[j] * 8))
        if future.any():
            at = dt[future].min()
            first = future & (dt == at)
            if (first & forward).any() and (first & back).any():
                ties += 1
            else:
                label[j] = int((first & back).any())
                wait[j] = at
    print("open prior same ties", n, early, same, ties, flush=True)
    ix, a, b, h, clear, label, wait, shots = [v[keep] for v in [ix, a, b, h, clear, label, wait, shots]]
    if extension is not None:
        return extension(d, x[:, :2], k, age, initial, ix, a, b, h, label, wait, log)
    frame = d.iloc[ix].reset_index(drop=True)
    frame["clock"] = frame.trigger_tick + 8 * h
    assert (
        not frame.duplicated(["trigger_row", "clock"]).any()
        or not frame.assign(a=a, b=b).duplicated(["trigger_row", "clock", "a", "b"]).any()
    )
    return frame, x[ix, h], x[ix, h + 1], k[ix], age[ix] + 8 * h, a, b, clear, label, wait, shots


def main():
    d, old, now, k, age, a, b, clear, y, wait, shots = openings()
    n = len(y)
    print("fresh, labels", n, np.bincount(y), flush=True)
    r = np.arange(n)
    live = now[:, :, 5] > 0
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    lock = np.exp(-degrees(now) / 16)
    before = np.exp(-degrees(old) / 16)
    peer = rotate(live)
    u = np.repeat(r, 2)
    slot = np.tile([0, 1], n)
    src = np.c_[a, b].ravel()
    dst = np.c_[b, a].ravel()
    assert clear[u, src, dst].all()
    dist = np.exp(-np.linalg.norm(now[r, a, :3] - now[r, b, :3], axis=1) / 600)
    movement = np.linalg.norm(now[:, :, :2] - old[:, :, :2], axis=2).clip(0, 40) / 32

    def block(s, t):
        buddies = live[u] & (np.arange(10) // 5 == s[:, None] // 5) & (np.arange(10) != s[:, None])
        covering = buddies & clear[u, :, t] & ready[u]
        support = (covering * lock[u, :, t]).max(1)
        base = np.c_[s == k[u], now[u, s, 5:8] / [100, 100, 5000], ready[u, s], shots[u, s], buddies.sum(1)]
        return (
            base,
            np.c_[movement[u, s], before[u, s, t]],
            lock[u, s, t],
            lock[u, peer[u, s], t],
            np.c_[support, covering.sum(1)],
        )

    left = block(src, dst)
    right = block(dst, src)
    blocks = [np.column_stack([v, w]) for v, w in zip(left, right, strict=True)]
    base = np.c_[np.ones(len(u)), slot, age[u] / 6400, dist[u], blocks[0]]
    current = np.c_[base, blocks[2]]
    history = np.c_[current, blocks[1]]
    full = np.c_[history, blocks[4]]
    bank = dict(
        base=base,
        current=current,
        prior=np.c_[base, blocks[1]],
        history=history,
        full=full,
        swap=np.c_[base, blocks[3], blocks[1], blocks[4]],
    )
    win = d.win.to_numpy().astype(float)
    state = [age / 6400, k >= 5]
    for team in (live & (np.arange(10) < 5), live & (np.arange(10) >= 5)):
        state.extend(
            [team.sum(1)] + [(now[:, :, j] * team).sum(1) / s for j, s in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
    state = np.column_stack(state)
    order = np.lexsort((b, a, d.clock, d.trigger_row))
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    rows = []
    keys = d.trigger_row.to_numpy()
    wt = 1 / np.bincount(np.unique(keys, return_inverse=True)[1])[np.unique(keys, return_inverse=True)[1]]
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                blocked = set(names[te].explode())
                tr &= names.map(blocked.isdisjoint).to_numpy()
                assert blocked.isdisjoint(names[tr].explode())
            masks.append((tr, te))
        pred = {key: joint(z, u, slot, y, masks, slots=2) for key, z in bank.items()}
        winner = {key: np.full(n, np.nan) for key in ["state", "direct", "stack", "compact"]}
        for tr, te in masks:
            nested = [(tr, ~tr)] + [(tr & (ids % 3 != f), tr & (ids % 3 == f)) for f in range(3)]
            assert all(t.any() and not np.intersect1d(ids[t], ids[v]).size for t, v in nested)
            p = joint(full, u, slot, y, nested, slots=2)
            np.testing.assert_allclose(p[te], pred["full"][te], atol=1e-6)
            direct = np.c_[state, full[::2, 3:]]
            for name, z in dict(
                state=state, direct=direct, stack=np.c_[direct, p[:, :2]], compact=np.c_[state, p[:, :2]]
            ).items():
                winner[name][te] = fit(np.c_[np.ones(n), z], win, None, ids, masks=[(tr, te)], sample_weight=wt)[te]
        for task, probs, pairs in [
            (
                "damage",
                pred,
                [
                    ("base", "base"),
                    ("current", "base"),
                    ("prior", "base"),
                    ("history", "current"),
                    ("full", "history"),
                    ("full", "swap"),
                    ("swap", "history"),
                    ("full", "base"),
                ],
            ),
            (
                "winner",
                winner,
                [
                    ("state", "state"),
                    ("direct", "state"),
                    ("stack", "direct"),
                    ("compact", "state"),
                    ("stack", "state"),
                ],
            ),
        ]:
            losses = {
                name: ((p - np.eye(3)[y]) ** 2).sum(1) if task == "damage" else (p - win) ** 2
                for name, p in probs.items()
            }
            for name, ref in pairs:
                p = probs[name]
                diff = losses[name] - losses[ref]
                sums = np.bincount(ids, weights=wt * diff)
                counts = np.bincount(ids, weights=wt)
                lo, hi = np.quantile(sums[sample].sum(1) / counts[sample].sum(1), [0.025, 0.975])
                if task == "damage":
                    conf = p[:, :2].max(1)
                    correct = p[:, :2].argmax(1) == y
                    lead = wait
                else:
                    conf = np.maximum(p, 1 - p)
                    correct = (p >= 0.5) == win
                    lead = np.zeros(n)
                candidates = order[conf[order] >= 0.6]
                calls = candidates[np.unique(keys[candidates], return_index=True)[1]]
                hits = calls[correct[calls]]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=n,
                        rounds=len(np.unique(keys)),
                        brier=np.average(losses[name], weights=wt),
                        delta=np.average(diff, weights=wt),
                        low=lo,
                        high=hi,
                        calls=len(calls),
                        expected=conf[calls].sum(),
                        hits=len(hits),
                        false_calls=len(calls) - len(hits),
                        early_damage_hits=(lead[hits] >= 32).sum(),
                    )
                )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldmutualgate16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
