"""First eligible gun death per round. Development spectator only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldlinkfixed16 import outcomes
from worldopenrisk16 import OUT, degrees, load, rays
from worldpreaim16 import fit
from worldutilityid16 import fit as joint
from worldutilityid16 import rotate


def killer_win(t_win, k):
    # chimera12 build.py records T wins. crocoitefeedraw16 puts T in slots 0 through 4.
    return (t_win == (k < 5)).astype(float)


def main(*, extension=None, prepare=None, quarter=False, prefix="worldrevstack16"):
    d, x, k, age, stop = load()
    live = x[:, 1, :, 5] > 0
    q = (
        d.assign(idx=np.arange(len(k)))
        .sort_values("trigger_tick")
        .drop_duplicates(["series", "demo", "round"])
        .idx.to_numpy()
    )
    q = q[live[q].reshape(-1, 2, 5).sum(2).min(1) >= 2]
    if quarter:
        q = q[stop[q] > 16]
        np.testing.assert_array_equal(x[q, 2, :, 5] > 0, live[q])
        np.testing.assert_array_equal(x[q, 3, :, 5] > 0, live[q])
    d = d.iloc[q].reset_index(drop=True)
    live, now, k, age = live[q], x[q, 1], k[q], age[q]
    n = len(k)
    _, _, ties, actors, targets = outcomes(d, k, np.full(n, 3), detail=True)
    a, b = actors[:, 0], targets[:, 0]
    ok = (
        (a >= 0)
        & (a < 10)
        & (b >= 0)
        & (a // 5 != b // 5)
        & live[np.arange(n), a.clip(0, 9)]
        & live[np.arange(n), b.clip(0, 9)]
    )
    first = np.where(ok, 10 * a + b, 100)
    team = np.arange(10) // 5
    u, i, j = np.where(live[:, :, None] & live[:, None, :] & (team[:, None] != team))
    slot = 10 * i + j
    assert (first[u] == slot).sum() == ok.sum()
    own = live & (team == k[:, None] // 5)
    enemy = live & ~own
    wall, smoke = rays(d, now, age / 64)
    clear = wall & ~smoke & (now[:, :, 14, None] < 0.1)
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    aim = np.exp(-degrees(now) / 16)
    near = np.exp(-np.linalg.norm(now[u, i, :3] - now[u, j, :3], axis=1) / 600)

    def attrs(i, j):
        return np.c_[
            i == k[u],
            now[u, i, 5] / 100,
            now[u, i, 7] / 5000,
            ready[u, i],
            clear[u, i, j],
            aim[u, i, j],
            aim[u, i, j] * clear[u, i, j] * ready[u, i],
        ]

    base = np.c_[np.ones(len(u)), near, i == k[u], j == k[u], i >= 5]
    full = np.c_[base, attrs(i, j)[:, 1:], attrs(j, i)[:, 1:]]

    def pool(mask):
        out = np.zeros((n, full.shape[1]))
        np.maximum.at(out, u[mask], full[mask])
        return out[:, 1:]

    attacking = enemy[u, i]
    revenge = attacking & (j == k[u])
    other = attacking & ~revenge

    def summary(side):
        return np.c_[side.sum(1), (now[:, :, 5] * side).sum(1) / 100, (now[:, :, 7] * side).sum(1) / 5000]

    design = np.c_[
        np.ones(n), k >= 5, age / 6400, summary(own), summary(enemy), pool(revenge), pool(other), pool(~attacking)
    ]
    # chimera12 build.py records T wins. crocoitefeedraw16 puts T in slots 0 through 4.
    y = killer_win(d.win.to_numpy(), k)
    np.testing.assert_array_equal(y, np.where(k < 5, d.win, 1 - d.win))
    labels = np.zeros((n, 101), int)
    labels[u, slot] = np.where(revenge, 1, np.where(other, 2, 3))
    truth = labels[np.arange(n), first]
    print(n, np.bincount(truth), ties[:, 0].sum(), flush=True)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    den = np.bincount(ids)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    peer = rotate(live)[u, i]
    assert (peer != i).all()
    if prepare is not None:
        extension = prepare(d, now, x[q, 0], age, live, k, u, i, j, full, **({"updated": x[q, 3]} if quarter else {}))
    rows = []
    calls = []
    lag = np.zeros(n, int)
    with np.load(OUT / "popfire-local.npz") as archive:
        log = archive["events"]
    for ix in np.where(truth == 1)[0]:
        key, t = d.trigger_row.iloc[ix], d.trigger_tick.iloc[ix]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, stamp, src, v, _, kind, _ = log[lo:hi].T
        tick = stamp[(stamp > t) & (kind == 1)].min()
        assert ((stamp == tick) & (kind == 1) & (src == a[ix]) & (v == k[ix])).any()
        lag[ix] = tick - t
    assert lag.max() <= 128
    if quarter:
        assert (lag[truth == 1] > 16).all()
        lag[truth == 1] -= 16
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        def report(task, name, ref, loss, baseline, split=split, *, subset=None):
            groups, counts = ids, den
            if subset is not None:
                groups = ids[subset]
                counts = np.bincount(groups, minlength=ids.max() + 1)[sample].sum(1)
                assert (counts > 0).all()
                loss, baseline = loss[subset], baseline[subset]
            delta = loss - baseline
            lo, hi = np.quantile(
                np.bincount(groups, weights=delta, minlength=ids.max() + 1)[sample].sum(1) / counts, [0.025, 0.975]
            )
            rows.append(
                dict(
                    split=split,
                    task=task,
                    model=name,
                    ref=ref,
                    n=len(loss),
                    brier=loss.mean(),
                    reference=baseline.mean(),
                    delta=delta.mean(),
                    low=lo,
                    high=hi,
                )
            )

        p = joint(full, u, slot, first, masks, slots=100)
        if extension is not None:
            extension(split, masks, ids, full, u, slot, first, labels, truth, lag, y, design, p, report, calls)
            continue
        prior = joint(base, u, slot, first, masks, slots=100)
        swapped = p.copy()
        swapped[u, slot] = p[u, peer * 10 + j]
        np.testing.assert_allclose(swapped.sum(1), 1)

        def responder(prob):
            r = np.zeros((n, 11))
            r[np.arange(n)[:, None], np.arange(10)] = prob[np.arange(n)[:, None], np.arange(10) * 10 + k[:, None]]
            r[:, 10] = 1 - r[:, :10].sum(1)
            return r

        target = responder(np.eye(101)[first])
        pred = responder(p)
        choice = pred[:, :10].argmax(1)
        prob = pred[np.arange(n), choice]
        for threshold in [0.25, 0.4]:
            call = prob >= threshold
            hit = call & (truth == 1) & (choice == a)
            calls.append(
                dict(
                    split=split,
                    threshold=threshold,
                    alerts=call.sum(),
                    correct=hit.sum(),
                    wrong_player=(call & (truth == 1) & ~hit).sum(),
                    no_trade=(call & (truth != 1)).sum(),
                    expected=prob[call].sum(),
                    positive=(truth == 1).sum(),
                    median_seconds=np.median(lag[hit]) / 64,
                    half_second=(hit & (lag >= 32)).sum(),
                )
            )
        for name, v in [("geometry", prior), ("swapped", swapped)]:
            report("responder", "full", name, ((pred - target) ** 2).sum(1), ((responder(v) - target) ** 2).sum(1))
        report(
            "revenge",
            "full",
            "geometry",
            (pred[:, 10] - target[:, 10]) ** 2,
            (responder(prior)[:, 10] - target[:, 10]) ** 2,
        )
        mass = np.column_stack([(p * (labels == c)).sum(1) for c in range(4)])
        np.testing.assert_allclose(mass.sum(1), 1)
        win = dict(direct=fit(design, y, None, ids, masks=masks))
        for name, code in [("pooled", np.array([[0, 0], [1, 0], [1, 0], [0, 1]])), ("linked", np.eye(4)[:, 1:])]:
            _, co = fit(np.c_[design, code[truth]], y, None, ids, masks=masks, coefficients=True)
            w = design.shape[1]
            win[name] = (mass * expit((design * co[:, :w]).sum(1, keepdims=True) + co[:, w:] @ code.T)).sum(1)
        for model, ref in [("linked", "pooled"), ("linked", "direct"), ("pooled", "direct")]:
            report("winner", model, ref, (win[model] - y) ** 2, (win[ref] - y) ** 2)
        print(split, flush=True)
    out = pd.DataFrame(rows)
    print(out.round(6).to_string(index=False))
    if extension is not None:
        pd.DataFrame(calls).to_csv(OUT / f"{prefix}_calls.csv", index=False)
        out.to_csv(OUT / f"{prefix}_scores.csv", index=False)
        return
    pd.DataFrame(calls).to_csv(OUT / "worldrevenge16_calls.csv", index=False)
    out.to_csv(OUT / "worldrevenge16_scores.csv", index=False)


if __name__ == "__main__":
    main()
