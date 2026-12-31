"""First team intervention or immediate trade after a fresh nonlethal injury. Development only."""

import numpy as np
import pandas as pd
from refugegrid16 import OUT, development, read
from worldlinkorder16 import degrees, joint, rays, rotate
from worldpreaim16 import fit


def data(*, extension=None):
    z = read()
    a, b = z["i"], z["j"]
    x = z["x"][:, z["off"] == 0][:, 0]
    h = np.arange(len(x))
    use = (x[h, a, 5] > 0) & (x[h, b, 5] > 0)
    a, b, x, r, t, end, start, dmg = [
        v[use] for v in (a, b, x, z["r"], z["tick"], z["remaining"], z["start"], z["dmg"])
    ]
    d = development()[0].iloc[r].reset_index(drop=True)
    n = len(a)
    assert (t < z["plant"][use]).all() and (end >= 0).all()
    team = np.arange(10) // 5
    helper = (x[:, :, 5] > 0) & (team == b[:, None] // 5) & (np.arange(10) != b[:, None])
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    target = np.full(n, 20)
    leads = np.zeros((n, 2), int)
    cues = np.zeros((n, 10, 3))
    ties = none = 0
    for q, key in enumerate(r):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, src, v, gun, kind, hp = log[lo:hi].T
        dt = tick - t[q]
        recent = (dt <= 0) & (dt > -32) & (src >= 0) & (src < 10)
        for j, mask in enumerate([(kind == 2) & (gun == 1), kind == 3, (kind == 0) & (v == a[q]) & (hp > 0)]):
            take = recent & mask
            np.maximum.at(cues[q, :, j], src[take], np.exp(dt[take] / 12))
        death = (kind == 1) & (dt > 0) & (dt <= min(128, end[q]))
        times = np.unique(dt[death])[:2]
        none += len(times) == 0
        for j, at in enumerate(times):
            hit = death & (dt == at)
            if hit.sum() != 1:
                ties += 1
                break
            i, dst = src[hit].item(), v[hit].item()
            leads[q, j] = at
            if dst == a[q] and 0 <= i < 10 and helper[q, i]:
                target[q] = 10 * j + i
                break
            if not (j == 0 and i == a[q] and dst == b[q]):
                break
    print(
        "eligible,none,ties,no helper",
        n,
        none,
        ties,
        (~helper.any(1)).sum(),
        "direct/trade",
        np.bincount(target // 10),
        flush=True,
    )
    wall, fog = rays(d, x, (t - start) / 64)
    clear = wall & ~fog & (x[:, :, 14, None] < 0.1)
    aim = np.exp(-degrees(x) / 16)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 600)
    rows = np.arange(n)
    u, c = np.where(helper)

    def state(h):
        return np.c_[x[rows, h, 5] / 100, x[rows, h, 7] / 5000, ready[rows, h], cues[rows, h, 0]]

    base = np.c_[
        np.ones(n),
        a >= 5,
        (t - start) / 6400,
        dmg / 100,
        state(a),
        state(b),
        helper.sum(1),
        (x[:, :, 5] > 0).sum(1),
        near[rows, a, b],
        clear[rows, a, b],
        clear[rows, b, a],
        aim[rows, a, b],
        aim[rows, b, a],
    ]
    i, j = a[u], b[u]
    context = np.c_[base[u], near[u, c, i], near[u, c, j], x[u, c, 5] / 100, x[u, c, 7] / 5000, ready[u, c]]
    sight = np.c_[
        context,
        clear[u, c, i],
        clear[u, i, c],
        aim[u, c, i],
        aim[u, i, c],
        aim[u, c, i] * clear[u, c, i],
        aim[u, i, c] * clear[u, i, c],
    ]
    full = np.c_[sight, cues[u, c]]

    def expand(m):
        return np.block([[m, np.zeros_like(m)], [m, m]])

    perm = rotate(helper)[u, c]
    assert helper[u, perm].all()
    pooled = np.zeros((n, full.shape[1] - base.shape[1]))
    np.maximum.at(pooled, u, full[:, base.shape[1] :])
    resources = x[:, :, 5:8] / [100, 100, 5000]
    totals = []
    for side in (team == b[:, None] // 5, team == a[:, None] // 5):
        live = side & (x[:, :, 5] > 0)
        totals.extend([live.sum(1), (resources * live[:, :, None]).sum(1)])
    direct = np.column_stack([base, pooled, *totals])
    win = (d.win.to_numpy() == (b < 5)).astype(float)
    if extension is not None:
        return extension(d, z, use, x, a, b, clear, helper, direct, win, cues, log)
    return (
        d,
        t,
        target,
        leads,
        u,
        c,
        perm,
        direct,
        win,
        dict(base=expand(context), sight=expand(sight), full=expand(full)),
    )


def main():
    d, t, target, leads, u, c, perm, direct, win, bank = data()
    n = len(d)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    output = []
    calls = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert not np.intersect1d(ids[tr], ids[te]).size
            masks.append((tr, te))
        preds = {name: joint(m, np.r_[u, u], np.r_[c, 10 + c], target, masks, slots=20) for name, m in bank.items()}
        p = preds["full"]
        swapped = p.copy()
        for offset in (0, 10):
            swapped[u, c + offset] = p[u, perm + offset]
        np.testing.assert_allclose(swapped.sum(1), 1)
        preds["swap"] = swapped
        winner = dict(direct=fit(direct, win, None, ids, masks=masks, sample_weight=wt), response=np.full(n, np.nan))
        for tr, te in masks:
            nested = [(tr, ~tr)] + [(tr & (ids % 3 != h), tr & (ids % 3 == h)) for h in range(3)]
            assert all(a.any() and b.any() and not np.intersect1d(ids[a], ids[b]).size for a, b in nested)
            forecast = joint(bank["full"], np.r_[u, u], np.r_[c, 10 + c], target, nested, slots=20)
            np.testing.assert_allclose(forecast[te], p[te], atol=1e-6)
            stack = np.c_[direct, forecast[:, :10].sum(1), forecast[:, 10:20].sum(1)]
            winner["response"][te] = fit(stack, win, None, ids, masks=[(tr, te)], sample_weight=wt)[te]
        for task in ("joint", "intervene", "trade", "winner"):
            losses = {}
            for name, prob in preds.items():
                if task == "winner":
                    losses = {key: (v - win) ** 2 for key, v in winner.items()}
                    break
                if task == "joint":
                    losses[name] = ((prob - np.eye(21)[target]) ** 2).sum(1)
                    continue
                off = 0 if task == "intervene" else 10
                label = np.where(target // 10 == off // 10, target % 10, 10)
                block = prob[:, off : off + 10]
                losses[name] = ((np.c_[block, 1 - block.sum(1)] - np.eye(11)[label]) ** 2).sum(1)
                if name != "full":
                    continue
                confidence = block.max(1)
                correct = block.argmax(1) == label
                for cut in [0.05, 0.1, 0.2, 0.3]:
                    ix = np.flatnonzero(confidence >= cut)
                    order = ix[np.lexsort((-confidence[ix], t[ix], rounds[ix]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    hits = take[correct[take]]
                    lead = leads[hits, off // 10]
                    assert (lead > 0).all()
                    calls.append(
                        dict(
                            split=split,
                            task=task,
                            cut=cut,
                            rounds=rounds.max() + 1,
                            positive=np.unique(rounds[label < 10]).size,
                            calls=len(take),
                            correct=len(hits),
                            false=len(take) - len(hits),
                            expected=confidence[take].sum(),
                            median_s=np.median(lead) / 64 if len(hits) else None,
                            early=(lead >= 32).sum(),
                            early_first=(leads[hits, 0] >= 32).sum(),
                        )
                    )
            for model, ref in (
                [("response", "direct")]
                if task == "winner"
                else [("sight", "base"), ("full", "sight"), ("full", "base"), ("full", "swap")]
            ):
                loss, other = losses[model], losses[ref]
                diff = loss - other
                sums = np.bincount(ids, weights=wt * diff)
                low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
                output.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        ref=ref,
                        n=n,
                        brier=wt @ loss / wt.sum(),
                        reference=wt @ other / wt.sum(),
                        delta=wt @ diff / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
        print(split, flush=True)
    for name, values in dict(scores=output, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjurylink16_{name}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
