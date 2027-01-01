"""Simultaneous coverage, first damage and killer-side wins at five seconds."""

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelayduel16 import choose
from worldrelayprogress16 import OUT, data, fit, rotate


def context(d):
    n = len(d)
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all()
        x = f["x"][idx][:, f["offsets"] == 320][:, 0]
    live = x[:, :, 5] > 0
    wall, smoke = rays(d, x, d.age.to_numpy() + 5)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1) & live[:, :, None] & live[:, None, :]
    t = np.arange(n)[:, None]
    fake = x.copy()
    fake[:, :, 3:5] = x[t, rotate(live), 3:5]
    focus = np.exp(-degrees(x) / 16) * clear
    wrong = np.exp(-degrees(fake) / 16) * clear
    eye = x[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * x[:, :, 11]
    fire = np.zeros((n, 10))
    code = np.full(n, 2)
    lead = np.full(n, 999)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for h, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick - 320
        sel = (dt <= 0) & (dt > -32) & (kind == 2) & (gun == 1) & (a >= 0) & (a < 10)
        np.maximum.at(fire[h], a[sel], np.exp(dt[sel] / 16))
        hit = (
            (dt > 0)
            & (dt <= 64)
            & (kind == 0)
            & (hp > 0)
            & (gun == 1)
            & (a >= 0)
            & (a < 10)
            & (b >= 0)
            & (b < 10)
            & (a // 5 != b // 5)
        )
        lead[h] = dt[hit].min(initial=999)
        side = np.unique(a[hit & (dt == lead[h])] // 5)
        if len(side) == 1:
            code[h] = side[0]

    def side_features(src, dst):
        origin = eye[:, src]
        vec = origin[:, :, None, :] - eye[:, None, dst, :]
        dist = np.linalg.norm(vec, axis=3)
        vec /= dist[:, :, :, None].clip(min=1)
        i, j = np.triu_indices(5, 1)
        width = np.sqrt(((1 - (vec[:, i] * vec[:, j]).sum(3)) / 2).clip(0, 1))
        active = live[:, src, None] & live[:, None, dst]
        lines = clear[:, src, dst]
        score = focus[:, src, dst]
        emitted = fire[:, src] * live[:, src]

        def top(z):
            return z.max((1, 2))

        indiv = np.c_[
            (x[:, src, 7] * live[:, src]).sum(1) / 25000,
            top(active * np.exp(-dist / 600)),
            lines.sum((1, 2)) / 5,
            top(score),
            np.sort(score.max(2), axis=1)[:, -2],
            emitted.max(1),
            top(score * emitted[:, :, None]),
        ]

        def pair(q):
            shared = np.minimum(q[:, i], q[:, j])
            recent = np.minimum(emitted[:, i], emitted[:, j])
            return np.c_[top(shared), top(shared * width), top(shared * recent[:, :, None])]

        return indiv, pair(score), pair(wrong[:, src, dst]), top((lines[:, i] & lines[:, j]) * width)

    a, b = slice(0, 5), slice(5, 10)
    aa, ac, aw, ax = side_features(a, b)
    ba, bc, bw, bx = side_features(b, a)
    print(
        "shared, both within 15 degrees, both recently fired",
        sum(np.maximum(ax, bx) > 0),
        sum(np.maximum(ac[:, 0], bc[:, 0]) >= np.exp(-15 / 16)),
        sum(np.maximum(ac[:, 2], bc[:, 2]) > 0),
    )
    return (
        [
            np.c_[aa[:, :2], ba[:, :2]],
            np.c_[aa[:, 2:5], ba[:, 2:5]],
            np.c_[aa[:, 5:], ba[:, 5:]],
            np.c_[ac, bc],
            np.c_[aw, bw],
        ],
        code,
        lead,
    )


def run():
    d, state, _, _, _, _ = data()
    n = len(d)
    blocks, code, lead = context(d)
    sign = np.where(d.k.to_numpy() < 5, 1, -1)[:, None]
    y = d.win.to_numpy(copy=True)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    den = boot(np.ones(n))
    parts = [state, *blocks]
    names = ["routes", "range", "sight", "individual", "shared", "swapped"]
    flags = [
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 0, 1],
    ]
    masks = np.repeat(flags, [v.shape[1] for v in parts], axis=1)
    z = np.column_stack(parts)
    features = (z[:, None, None, :] * np.eye(3)[None, :, :, None]).reshape(n, 3, -1)
    truth = np.eye(3)[code]
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
        splits = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                held = set(teams[te].explode())
                tr &= teams.map(held.isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            splits.append((tr, te))
        pred = choose(
            features, np.ones_like(truth, bool), np.ones(n, bool), truth, np.ones(n), splits, np.tile(masks, (1, 3))
        )
        losses = ((pred - truth) ** 2).sum(2)
        wins = []
        for j, name in enumerate(names):
            ref = [0, 0, 1, 2, 3, 3][j]
            extra = np.column_stack([v for v, use in zip(parts, flags[j], strict=True) if use])[:, state.shape[1] :]
            a = np.c_[state, sign * state[:, -12:], extra, sign * extra]
            win = fit(a, y, None, s, masks=splits)
            wins.append((y - win) ** 2)
            delta = wins[j] - wins[ref]
            diff = losses[j] - losses[ref]
            lo, hi = np.quantile(boot(delta) / den, [0.025, 0.975])
            l, h = np.quantile(boot(diff) / den, [0.025, 0.975])
            p = pred[j, :, :2]
            call = p.max(1) >= 0.5
            right = call & (p.argmax(1) == code)
            rows.append(
                dict(
                    split=split,
                    model=name,
                    ref=names[ref],
                    n=n,
                    events=sum(code < 2),
                    win=wins[j].mean(),
                    delta=delta.mean(),
                    low=lo,
                    high=hi,
                    damage=losses[j].mean(),
                    change=diff.mean(),
                    damage_low=l,
                    damage_high=h,
                    calls=sum(call),
                    hits=sum(right),
                    expected=p[call].max(1).sum(),
                    early=sum(right & (lead >= 16)),
                    lead=np.median(lead[right]) if right.any() else np.nan,
                    false20=sum(call & ~right) * 20 / n,
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelayfocus16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
