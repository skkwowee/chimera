"""Conditional event-order diagnostic, first opposing kill in three seconds.

Both sides then lose at least one player within the next two seconds.
'Return first' means the original killer's side loses a player before the
victim side loses another. Round models use future counts and timing only
to audit value, never as a forecast from the pre-kill state.
"""

import numpy as np
import pandas as pd
from forkmix16 import fit
from history16 import OUT, development, folds, load_forecasts
from replychain16 import design
from replyedge16 import I, J, labels


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    s = h[:, -1]
    live = s[..., 5] > 0
    first, reply = labels(live)
    r, e = np.where(first[:, :50])
    k, v = I[e], J[e]
    side = v // 5
    own = np.arange(10) // 5 == side[:, None]
    data = np.load(OUT / "outcomes-local.npz")
    ticks = data["when"][r]
    dt = ticks - data["when"][r, v, None]
    future = (dt > 0) & (dt <= 128)
    lag = np.where(future, dt, 999)
    extra = np.where(own, lag, 999).min(1)
    ret = np.where(~own, lag, 999).min(1)
    both = (extra <= 128) & (ret <= 128)
    clean = both & (extra != ret)
    single = clean & (future.sum(1) == 2)
    before = ret < extra
    trade = reply[r, e]
    immediate = trade & (dt[np.arange(len(r)), k] == ret)
    credited = (data["who"][r] >= 0) & (data["who"][r] // 5 != np.arange(10) // 5)
    strict = single & (~future | credited).all(1)
    win = np.where(side == 0, d.win.to_numpy()[r], 1 - d.win.to_numpy()[r])
    survivors = live[r] & ((ticks == 0) | (dt > 128))
    assert (survivors.sum(1) == live[r].sum(1) - 1 - future.sum(1)).all()
    counts = [side, s[r, 0, 13], d.seconds.to_numpy()[r] / 100]
    for group in (own, ~own):
        alive = survivors & group
        counts.extend(
            [alive.sum(1), ~alive.any(1), (alive * s[r, :, 5]).sum(1) / 100, (alive * s[r, :, 7]).sum(1) / 5000]
        )
    base = np.column_stack(counts)
    order = np.where(clean, 2 * before.astype(float) - 1, 0)
    timing = np.c_[order, np.where(clean, (extra - ret) / 128, 0), np.where(clean, np.minimum(extra, ret) / 128, 0)]
    value = dict(
        counts=base,
        order=np.c_[base, order],
        timing=np.c_[base, timing],
        trade=np.c_[base, trade & clean],
        joint=np.c_[base, trade & clean, timing],
    )
    a, b, _, z = design(h)
    use = first[a, b]
    np.testing.assert_array_equal(a[use], r)
    np.testing.assert_array_equal(b[use], e)
    order_x = {key: z[key][use] for key in ("base", "exact", "matched")}
    del z
    sel = r < n
    rows = []
    for scope, flag in dict(
        both=both,
        ties=both & ~clean,
        clean=clean,
        strict=strict,
        trade=clean & trade,
        other=clean & ~trade,
        strict_trade=strict & trade,
        strict_other=strict & ~trade,
    ).items():
        mask = flag & sel
        q = mask & before
        m = mask & (extra < ret)
        rows.append(
            dict(
                task="audit",
                scope=scope,
                windows=mask.sum(),
                series=d.series.iloc[r[mask]].nunique(),
                return_first=q.sum(),
                extra_first=m.sum(),
                trade=trade[mask].sum(),
                trade_first_opposing=immediate[mask].sum(),
                return_first_wins=win[q].sum(),
                extra_first_wins=win[m].sum(),
                wins=win[mask].sum(),
            )
        )
    for split in ("teams", "maps"):
        for task, y, x in [("return_first", before, order_x), ("victim_side_win", win, value)]:
            predict_order = task == "return_first"
            pred = {key: np.full(len(r), np.nan) for key in x}
            if predict_order:
                pred["prior"] = np.full(len(r), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                test = np.flatnonzero(np.isin(r, te) & clean)
                if not len(test):
                    continue
                if predict_order:
                    train &= clean
                    pred["prior"][test] = y[train].mean()
                for key, fields in x.items():
                    pred[key][test] = fit(fields, y, train, test)
            pairs = (
                [("prior", "exact"), ("base", "exact"), ("matched", "exact")]
                if predict_order
                else [("counts", "order"), ("counts", "timing"), ("counts", "trade"), ("trade", "joint")]
            )
            for scope, flag in [("clean", clean), ("strict", strict)]:
                mask = sel & flag
                series = d.series.iloc[r[mask]].to_numpy()
                groups = np.unique(series, return_inverse=True)[1]
                g = groups.max() + 1
                draw = np.random.default_rng(1515).integers(0, g, (20000, g))
                mass = np.bincount(groups)[draw].sum(1)
                for ref, key in pairs:
                    u = (pred[ref][mask] - y[mask]) ** 2
                    w = (pred[key][mask] - y[mask]) ** 2
                    assert np.isfinite(u + w).all()
                    diff = np.bincount(groups, weights=u - w)
                    lo, hi = np.quantile(diff[draw].sum(1) / mass, [0.025, 0.975])
                    rows.append(
                        dict(
                            task=task,
                            scope=scope,
                            windows=mask.sum(),
                            series=g,
                            split=split,
                            control=ref,
                            model=key,
                            reference=u.mean(),
                            brier=w.mean(),
                            gain=(u - w).mean(),
                            lower=lo,
                            upper=hi,
                            improved=(diff > 0).sum(),
                        )
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "replysequence.csv", index=False)
    for _, table in frame.groupby(frame.task == "audit"):
        print(table.dropna(axis=1, how="all").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
