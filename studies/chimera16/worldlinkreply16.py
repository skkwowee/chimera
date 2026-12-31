"""Predict exact next kill and immediate trade branches at the trigger tick. Development only."""

import numpy as np
import pandas as pd
from worldlinkfixed16 import OUT, outcomes, run
from worldlinkorder16 import degrees, joint


def study(d, k, past, now, enemy, r, s, z, y, lag, clear, *, extension=None):
    use = enemy.sum(1) >= 2
    d = d.loc[use].reset_index(drop=True)
    k, now, clear, lag = (v[use] for v in (k, now, clear, lag))
    n = len(k)
    _, _, ties, src, v = outcomes(d, k, np.full(n, 3), detail=True)
    live = now[:, :, 5] > 0
    team = np.arange(10) // 5
    u, a, b = np.where(live[:, :, None] & live[:, None, :] & (team[:, None] != team))
    slot = a * 10 + b
    actual = (src[:, 0] >= 0) & (src[:, 0] < 10) & (v[:, 0] >= 0) & (src[:, 0] // 5 != v[:, 0] // 5)
    first = np.where(actual, src[:, 0] * 10 + v[:, 0], 100)
    observed = first[u] == slot
    linked = actual & (src[:, 0] == v[:, 1]) & (src[:, 1] >= 0) & (src[:, 1] < 10) & (src[:, 1] // 5 == v[:, 0] // 5)
    assert linked.sum() == 227 and not ties[linked].any()
    # A dead grenade thrower cannot appear as a living candidate.
    available = np.zeros(n, bool)
    available[u[observed]] = True
    print("unsupported first,linked", (actual & ~available).sum(), (linked & ~available).sum(), flush=True)
    first[~available] = 100
    candidate = live[u] & (team == b[:, None] // 5) & (np.arange(10) != b[:, None])
    edge, c = np.where(candidate)
    q = u[edge]
    good = observed[edge] & linked[q] & (c == src[q, 1])
    print("linked outside living candidate set", linked.sum() - good.sum(), flush=True)
    linked = np.bincount(q[good], minlength=n) > 0
    assert good.sum() == linked.sum()
    response = np.full(len(u), 10)
    response[edge[good]] = c[good]
    count = candidate.sum(1)
    many = good & (count[edge] >= 2)
    print("pairs,triples,multiple", len(u), len(edge), many.sum(), flush=True)
    aim = np.exp(-degrees(now) / 16)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    lock = clear * aim * ready[:, :, None]
    dist = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=3)
    near = np.exp(-dist / 600)
    shots = np.zeros_like(live, float)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for j, (key, t) in enumerate(zip(d.trigger_row, d.trigger_tick, strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, h, _, gun, kind, _ = log[lo:hi].T
        fire = (kind == 2) & (gun == 1) & (h >= 0) & (h < 10) & (stamp <= t) & (stamp > t - 32)
        np.maximum.at(shots[j], h[fire], np.exp((stamp[fire] - t) / 12))

    def design(i, j):
        return np.c_[
            i == k[u],
            now[u, i, 5] / 100,
            now[u, i, 7] / 5000,
            ready[u, i],
            shots[u, i],
            clear[u, i, j],
            aim[u, i, j],
            lock[u, i, j],
        ]

    pair = np.c_[np.ones(len(u)), a >= 5, live.sum(1)[u], near[u, a, b], design(a, b), design(b, a)]
    aa, bb = a[edge], b[edge]
    base = np.c_[
        np.ones(len(q)),
        count[edge],
        near[q, aa, bb],
        lock[q, aa, bb],
        lock[q, bb, aa],
        shots[q, aa],
        near[q, c, bb],
        near[q, c, aa],
    ]
    full = np.c_[
        base,
        c == k[q],
        now[q, c, 5] / 100,
        now[q, c, 7] / 5000,
        ready[q, c],
        shots[q, c],
        clear[q, c, aa],
        aim[q, c, aa],
        lock[q, c, aa],
        lock[q, aa, c],
    ]
    # Rotate the allocation within each possible response set while preserving branch mass.
    start = np.cumsum(count) - count
    perm = start[edge] + (np.arange(len(q)) - start[edge] + 1) % count[edge]
    assert (edge[perm] == edge).all() and ((c[perm] != c) == (count[edge] > 1)).all()
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        rate = np.zeros(n)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert not np.intersect1d(ids[tr], ids[te]).size
            masks.append((tr, te))
            rate[te] = np.average((v[tr, 0] // 5 == k[tr] // 5), weights=wt[tr] * linked[tr])
        p = joint(pair, u, slot, first, masks, slots=100)[u, slot]
        conditional = [(tr[u] & observed, te[u]) for tr, te in masks]

        def predict(x, conditional=conditional):
            return joint(x, edge, c, response, conditional)[edge, c]

        h = predict(full)
        bank = dict(
            full=h,
            near=predict(base),
            rotated=h[perm],
            uniform=np.bincount(edge, weights=h, minlength=len(u))[edge] / count[edge],
        )
        if extension is not None:
            extension(split, d, ids, rounds, log, q, c, aa, bb, good, linked, src, v, p[edge], bank)
            continue
        losses = {}
        for name, prob in bank.items():
            mass = p[edge] * prob
            named = np.zeros((n, 10))
            np.add.at(named, (q, c), mass)
            anylink = named.sum(1)
            assert (anylink <= 1 + 1e-7).all()
            truth = np.eye(11)[np.where(linked, src[:, 1], 10)]
            losses["named", name] = ((np.c_[named, 1 - anylink] - truth) ** 2).sum(1)
            losses["branch", name] = np.bincount(q, weights=(mass - good) ** 2, minlength=n) + (anylink - linked) ** 2
            losses["binary", name] = (anylink - linked) ** 2
            if name == "full":
                side = np.bincount(q, weights=mass * (bb // 5 == k[q] // 5), minlength=n)
                truth_side = (v[:, 0] // 5 == k // 5) & linked
                for key, left in [("full", side), ("rate", anylink * rate)]:
                    losses["order", key] = (
                        (left - truth_side) ** 2
                        + (anylink - left - (linked & ~truth_side)) ** 2
                        + (anylink - linked) ** 2
                    )
            best = np.zeros(len(u))
            np.maximum.at(best, edge, prob)
            if name != "uniform":
                print(split, name, "conditional correct", int((prob[many] == best[edge[many]]).sum()), flush=True)
        for task, refs in dict(
            named=["near", "rotated", "uniform"], branch=["near", "rotated", "uniform"], binary=["near"], order=["rate"]
        ).items():
            for ref in refs:
                loss, other = losses[task, "full"], losses[task, ref]
                diff = loss - other
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=task,
                        ref=ref,
                        n=n,
                        linked=linked.sum(),
                        multiple=many.sum(),
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        pd.DataFrame(output).to_csv(OUT / "worldlinkreply16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    run(extension=study)
