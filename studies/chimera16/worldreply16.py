"""Retrospective second-kill race after a known early opening. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicofit16 import fit
from scipy.special import expit
from worldopen16 import OUT, I, J, compare, development, read


def data():
    z = read()
    d = development()[0]
    meta = d.groupby(["series", "demo", "round"]).first().reset_index()
    with np.load(OUT / "islegrid-local.npz") as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        use = z["live"].all(1) & (f["delay"][:, 0] <= 192)
        pos = f["pos"][use]
        delay = f["delay"][use]
        edge = np.concatenate([f["base"][use], f["front"][use]], 2)
        cue = f["cue"][use]
        wrong = f["wrong"][use]
    g = z["group"][use]
    assert len(np.unique(g)) == len(g)
    np.testing.assert_array_equal(g, d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[z["r"][use]])
    a, b = I[pos[:, 0]], J[pos[:, 0]]
    i, k = np.where((b[:, None] != I) & (b[:, None] != J))
    s, t = I[k], J[k]
    assert (np.bincount(i) == 40).all()
    y = (k == pos[i, 2]) & ((delay[i, 2] - delay[i, 0]) <= 128)
    same = s // 5 == a[i] // 5
    repeat = s == a[i]
    trade = t == a[i]
    roles = np.stack([repeat, same & ~repeat, trade, ~same & ~trade], 1)
    assert (roles.sum(1) == 1).all()
    assert y.sum() == ((delay[:, 2] - delay[:, 0]) <= 128).sum()
    print(len(g), roles[y].sum(0), flush=True)
    e = edge[i, k]
    clock = delay[i, 0, None] / 192
    role = np.c_[np.ones(len(i)), roles[:, :3], clock, clock * roles[:, :3]]
    space = np.c_[role, e[:, [0, 1, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 26]]]
    move = np.c_[space, e[:, [22, 23, 31, 32, 33, 34, 37, 38]]]
    aim = np.c_[move, e[:, [2, 3, 4, 5, 6, 7, 8, 27, 28, 29, 30, 35, 36]]]
    swap = aim.copy()
    ids = np.flatnonzero(trade).reshape(len(g), 4)
    swap[ids, move.shape[1] :] = aim[np.roll(ids, 1, axis=1), move.shape[1] :]
    view = np.c_[aim, e[:, 9:13]]
    models = dict(
        role=role,
        space=space,
        move=move,
        aim=aim,
        swap=swap,
        view=view,
        cue=np.c_[view, cue[i, k]],
        wrong=np.c_[view, wrong[i, k]],
    )
    folds = {q: (z[q + "_train"][:, use], z[q + "_test"][:, use]) for q in ("teams", "maps", "strict")}
    base = z["base"][use]
    side = 2 * (a // 5) - 1
    diff = base[:, :5, 8:11].sum(1) - base[:, 5:, 8:11].sum(1)
    ctx = np.c_[
        np.ones(len(g)),
        side,
        delay[:, 0] / 192,
        diff,
        base[np.arange(len(g)), a, 8:11] * side[:, None],
        base[np.arange(len(g)), b, 8:11] * side[:, None],
    ]
    return meta, g, folds, i, roles, y, models, ctx, z["target"][use] % 2


def forecast(x, y, i, tr, test):
    assert not (tr & test).any() and (test.sum(0) <= 1).all()
    out = np.zeros(len(i))
    for start in range(0, len(tr), 6):
        group = slice(start, start + 6)
        w = fit(x, y, i, tr[group].astype(float), True, pen=20)
        for coef, mask in zip(w, test[group], strict=True):
            raw = np.exp(x @ coef)
            idx = mask[i]
            out[idx] = raw[idx] / (1 + np.bincount(i, raw)[i[idx]])
    assert np.isfinite(out).all()
    return out


def price(ctx, win, tr, test, actual):
    idx = test.argmax(0)

    def coef(x):
        return fit(x, win * 0.998 + 0.001, np.arange(len(win)), tr.astype(float), True, pen=20)[idx]

    direct = expit((coef(ctx) * ctx).sum(1))
    sign = ctx[:, 1:2]
    w = coef(np.c_[ctx, sign * actual])
    raw = (ctx * w[:, : ctx.shape[1]]).sum(1)
    base = expit(raw)
    change = expit(raw[:, None] + sign * w[:, ctx.shape[1] :]) - base[:, None]
    return direct, base, change


def main():
    meta, g, folds, i, roles, y, models, ctx, win = data()
    rows = []
    audit = []

    def group(p):
        return (p[:, None] * roles).reshape(len(g), 40, 4).sum(1)

    for split, (tr, test) in folds.items():
        scores = {}
        ranks = {}
        direct, base, change = price(ctx, win, tr, test, group(y))
        winner = dict(direct=((direct - win) ** 2)[:, None])
        use = test.any(0)
        for key, x in models.items():
            p = forecast(x, y, i, tr, test)
            pred = base + (change * group(p)).sum(1)
            assert ((pred >= 0) & (pred <= 1)).all()
            winner[key] = ((pred - win) ** 2)[:, None]
            diff = (p - y).reshape(len(g), 40)
            race = (diff**2).sum(1) + diff.sum(1) ** 2
            byrole = (group(p) - group(y)) ** 2
            who = ((p - y) ** 2 * roles[:, 2]).reshape(len(g), 40).sum(1)
            trader = roles[:, 2]
            probs = p[trader].reshape(len(g), 4)
            actual = y[trader].reshape(len(g), 4)
            ranks[key] = probs
            ranks["near"] = models["space"][trader, 9].reshape(len(g), 4)
            if key == "aim":
                total = probs.sum(1)
                for threshold in [0, 0.2, 0.3, 0.4]:
                    show = use & (total >= threshold)
                    matched = actual[show].sum()
                    audit.append(
                        dict(
                            split=split,
                            threshold=threshold,
                            shown=show.sum(),
                            eligible=use.sum(),
                            expected=total[show].sum(),
                            actual=matched,
                            false_alarms=show.sum() - matched,
                            all_trades=actual[use].sum(),
                        )
                    )
            scores[key] = np.c_[race, byrole, who]
        err = {}
        for name, v in ranks.items():
            top = v == v.max(1, keepdims=True)
            err[name] = (1 - (top * actual).sum(1) / top.sum(1))[:, None]
        compare(
            rows,
            meta,
            g,
            use & actual.any(1),
            128,
            "observed_trade",
            split,
            err,
            [("aim", q) for q in ["near", "move", "swap"]],
            ["top1_error"],
        )
        tests = [
            ("aim", "swap"),
            ("space", "role"),
            ("move", "space"),
            ("aim", "move"),
            ("view", "aim"),
            ("cue", "view"),
            ("cue", "wrong"),
            ("view", "role"),
        ]
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "known",
            split,
            scores,
            tests,
            ["race", "repeat", "teammate", "trade", "other", "trader"],
        )
        compare(rows, meta, g, use, 128, "known", split, winner, tests + [("aim", "direct"), ("aim", "role")], ["win"])
        print(split, flush=True)
    pd.DataFrame(audit).to_csv(OUT / "worldreply16_alerts.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldreply16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
