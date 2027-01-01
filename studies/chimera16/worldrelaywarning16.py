"""First possible opening contact on the development clock grid."""

import numpy as np
import pandas as pd
from competition16 import degrees
from estuarygrid16 import OUT, development, flash, read
from worldpreaim16 import fit


def observations(current_only=False, *, range_grid=False, extension=None, field=None, history=False, tracking=None):
    z = read()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    key, t, a, b, gun, kind, hp = log.T
    hurt = (gun == 1) & (kind == 0) & (hp > 0) & (a >= 0) & (a < 10) & (b >= 0) & (b < 10) & (a // 5 != b // 5)
    first = np.full(max(key.max(), z["r"].max()) + 1, 2**60, dtype=np.int64)
    np.minimum.at(first, key[hurt], t[hurt])
    q = np.flatnonzero(z["live"].all(1) & (first[z["r"]] > z["tick"]))
    print("eligible rounds", len(np.unique(z["r"][q])))
    angle = degrees(z["x"][q, -1])
    line = z["wall"][q, 1] & ~z["screen"][q, 1] & ~flash(z)[q, :, None]
    projection = z["line"][q]
    possible = line | (projection.max(1) > 0)
    if current_only:
        possible = line
    if range_grid:
        pos = z["x"][q, -1, :, :3]
        team = np.arange(10) // 5
        possible = (team[:, None] != team[None, :]) & (np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3) <= 1200)
    score = np.where(possible, angle, 999)
    eligible = np.flatnonzero(score.min((1, 2)) <= 15)
    order = eligible[np.argsort(z["tick"][q[eligible]])]
    ids = order[np.unique(z["r"][q[order]], return_index=True)[1]]
    if range_grid:
        ids = order
    rows = q[ids]
    d = development()[0].iloc[z["row"][rows]].reset_index(drop=True)
    r = z["r"][rows]
    n = len(r)
    u = np.arange(n)
    i, j = np.divmod(score[ids].reshape(n, -1).argmin(1), 10)
    assert (i // 5 != j // 5).all()
    lag = first[r] - z["tick"][rows]
    assert (lag > 0).all() and (range_grid or len(np.unique(r)) == n)
    if range_grid:
        d["key"] = r
    pair = np.zeros(n, bool)
    directed = pair.copy()
    shared = np.full(n, -1, int)
    opening = np.full(n, -1, int)
    for l, k in enumerate(r):
        lo, hi = np.searchsorted(key, [k, k + 1])
        e = np.flatnonzero(hurt[lo:hi] & (t[lo:hi] == first[k])) + lo
        pairs = np.unique(np.minimum(a[e], b[e]) * 5 + np.maximum(a[e], b[e]) - 5)
        if len(pairs) == 1:
            opening[l] = pairs[0]
        if len(e) == 1:
            p, v = a[e[0]], b[e[0]]
            pair[l] = {p, v} == {i[l], j[l]}
            directed[l] = pair[l] and p == i[l]
            shared[l] = len({p, v} & {i[l], j[l]})
    if range_grid:
        d["opening_overlap_label"] = shared
        d["opening_pair_label"] = opening
        np.testing.assert_array_equal(shared == 2, pair)
    x = z["x"][rows, -1]
    fire = z["emit"][rows, 1] > 0
    dist = np.linalg.norm(x[u, i, :3] - x[u, j, :3], axis=1)

    def both(v):
        return np.c_[v[u, i, j], v[u, j, i]]

    base = np.c_[
        np.ones(n),
        i < 5,
        d.seconds.to_numpy() / 115,
        np.exp(-dist / 600),
        both(line[ids]),
        both(np.exp(-angle[ids] / 16)),
        fire[u, i],
        fire[u, j],
    ]

    def add(m):
        return np.c_[base, both(projection[ids, m]), both(projection[ids, m + 1])]

    print(
        "selected, pair, directed, timely pair, no damage by 1s",
        n,
        sum(pair & (lag <= 64)),
        sum(directed & (lag <= 64)),
        sum(pair & (lag >= 16) & (lag <= 64)),
        sum(lag > 64),
    )
    bank = dict(current=base, forward=add(0), reverse=add(2))
    if extension is not None:
        bank = extension(bank, z["x"][rows, -3:, :, :3], i, j)
    if field is not None:
        bank = field(
            bank, x, i, j, line[ids], projection[ids], angle[ids], fire, *((z["x"][rows, :, :, :3],) if history else ())
        )
    if tracking is not None:
        bank = tracking(bank, z["x"][rows], z["wall"][rows, 0] & ~z["screen"][rows, 0])
    return d, bank, lag, pair, directed


def run(current_only=False):
    d, bank, lag, pair, directed = observations(current_only)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(d)))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in [("pair", pair), ("directed", directed), ("timely", pair & (lag >= 16))]:
            y = target & (lag <= 64)
            preds = {m: fit(x, y, None, s, masks=masks) for m, x in bank.items()}
            for m, ref in [
                ("current", "current"),
                ("forward", "current"),
                ("reverse", "current"),
                ("forward", "reverse"),
            ]:
                p = preds[m]
                loss = (p - y) ** 2
                diff = loss - (preds[ref] - y) ** 2
                low, high = np.quantile(boot(diff) / denom, [0.025, 0.975])
                call = p >= 0.5
                hit = call & y
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=m,
                        ref=ref,
                        n=len(d),
                        events=y.sum(),
                        brier=loss.mean(),
                        delta=diff.mean(),
                        low=low,
                        high=high,
                        calls=call.sum(),
                        expected=p[call].sum(),
                        hits=hit.sum(),
                        early=sum(hit & (lag >= 16)),
                        half=sum(hit & (lag >= 32)),
                        lead=np.median(lag[hit]) if hit.any() else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    print(df[(df.split == "series") | ((df.model == "forward") & (df.ref == "current"))].to_string(index=False))
    return df.assign(trigger="current" if current_only else "either")


if __name__ == "__main__":
    pd.concat([run(), run(True)]).to_csv(OUT / "worldrelaywarning16_scores.csv", index=False, float_format="%.8f")
