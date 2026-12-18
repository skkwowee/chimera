"""Race to damage a different opponent before receiving firearm damage."""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from sklearn.linear_model import LogisticRegression


def design(h):
    x = h[:, -1]
    past = np.load(OUT / "spraypast-local.npy")
    live = x[:, :, 5] > 0
    r, i = np.where(live & (past[:, :, 0] > 0))
    age, v, rifle, kill = past[r, i].T
    j = np.arange(10)
    rival = live[r] & (j // 5 != i[:, None] // 5)
    other = rival & (j != v[:, None])
    assert (i // 5 != v // 5).all()
    gun = np.load(OUT / "fireclock-local.npz")
    count = gun["counts"][r, -1, i]
    delay = gun["age"][r, i]
    burst = (delay >= 0) & (delay <= 8) & (count >= 3)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[r, -1, i].T
    base = np.c_[
        age / 128,
        rifle,
        kill,
        burst,
        count / 6,
        np.where(delay >= 0, np.exp(-delay.clip(min=0) / 16), 0),
        ammo.clip(0, 30) / 30,
        reload == 1,
        kind >= 4,
        x[r, i, 5] / 100,
        x[r, i, 7] / 5000,
        other.sum(1) / 5,
    ]
    view = np.load(OUT / "pastview-local.npz")["possible"]
    ray = np.load(OUT / "cueshift-local.npz")
    projected = np.zeros((len(x), 10, 10), bool)
    projected[ray["r"], ray["i"], ray["j"]] = ray["rays"][:, 3]
    theta = degrees(x)
    diff = x[r, :, :3] - x[r, i, None, :3]
    near = np.exp(-np.linalg.norm(diff, axis=2) / 800)
    aim = np.exp(-theta[r, i] / 12)

    def pool(mask, z):
        return (mask * z).max(1)

    def profile(mask):
        cols = [pool(mask, near)]
        for a, b in [(i[:, None], j), (j, i[:, None])]:
            line = view[r[:, None], -1, a, b]
            old = view[r[:, None], -2, a, b]
            align = np.exp(-theta[r[:, None], a, b] / 12)
            openray = projected[r[:, None], a, b]
            cols.extend(pool(mask, u) for u in [line, old, align, align * line, near * line, align * openray, openray])
        return np.column_stack(cols)

    general = np.c_[base, profile(rival)]
    split = np.c_[general, profile(other)]
    # Remove another live opponent only when the hit victim is still alive.
    rank = (j - v[:, None]) % 5
    peer = np.where(other, rank, 10).argmin(1)
    fake = rival & ((j != peer[:, None]) | ~live[r, v, None])
    np.testing.assert_array_equal(fake.sum(1)[other.any(1)], other.sum(1)[other.any(1)])
    fine = np.load(OUT / "finepose-local.npy", mmap_mode="r")
    t = 16 - (age - 1) // 8 - 1
    pose = fine[r, t]
    vec = pose[:, :, :2] - pose[np.arange(len(r)), i, None, :2]
    bearing = np.degrees(np.arctan2(vec[:, :, 1], vec[:, :, 0]))
    current = np.degrees(np.arctan2(diff[:, :, 1], diff[:, :, 0]))

    def offset(k):
        src = bearing[np.arange(len(r)), k]
        gap = abs((current - src[:, None] + 180) % 360 - 180)
        ok = (pose[np.arange(len(r)), k, 5] > 0) & (pose[np.arange(len(r)), i, 5] > 0)
        closeness = np.exp(-gap / 15) * ok[:, None]
        return np.c_[
            split,
            *(
                pool(other, closeness * z)
                for z in [1, aim, view[r, -1, i], projected[r, i], burst[:, None], kill[:, None]]
            ),
        ]

    swap = (v // 5) * 5 + (v + 1) % 5
    fields = dict(
        state=base,
        all=general,
        placebo=np.c_[general, profile(fake)],
        distinct=split,
        swap=offset(swap),
        angle=offset(v),
    )
    for label, idx, sign in [("turn", -1, 1), ("reverse", -1, -1), ("prior", -9, 1)]:
        yaw = fine[r, idx, i, 3] - fine[r, idx - 1, i, 3]
        yaw = np.where(fine[r, idx - 1, i, 5] > 0, ((yaw + 180) % 360 - 180).clip(-30, 30), 0)
        projected_yaw = x[r, i, 3] + sign * yaw
        proximity = np.exp(-abs((current - projected_yaw[:, None] + 180) % 360 - 180) / 12)
        fields[label] = np.c_[
            split,
            abs(yaw) / 30,
            *(pool(other, proximity * z) for z in [1, view[r, -1, i], projected[r, i], burst[:, None]]),
        ]
    return r, i, other, rifle.astype(bool), burst, fields


def outcomes(r, i, other):
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    out = gun[r, i]
    back = gun[r, :, i]
    a = np.where(other & (out > 0) & (out <= 64), out, 999).min(1)
    b = np.where((back > 0) & (back <= 64), back, 999).min(1)
    return np.select([a < b, b < a], [1, 2], default=0), (a == b) & (a < 999)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, i, other, rifle, burst, fields = design(h)
    keep = other.any(1)
    r, i, other, rifle, burst = [v[keep] for v in (r, i, other, rifle, burst)]
    target, tie = outcomes(r, i, other)
    truth = np.eye(3)[target]

    def pool(p):
        buf = np.zeros((len(d), 2, 2))
        np.add.at(buf, (r, i // 5), p[:, 1:])
        return buf.reshape(len(d), 4)

    x = np.c_[context(d, h)[1], pool(truth)]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        slope = np.full((n, 4), np.nan)
        pred = {k: np.zeros_like(truth) for k in fields}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            reg = LogisticRegression(C=0.25, max_iter=500).fit(x[tr], d.win.to_numpy()[tr])
            slope[te] = reg.coef_[0, -4:] * ref[te, None] * (1 - ref[te, None])
            train = np.isin(r, tr)
            test = np.isin(r, te)
            if not test.any():
                continue
            for k, v in fields.items():
                model = LogisticRegression(C=0.25, max_iter=400, tol=1e-6).fit(v[keep][train], target[train])
                pred[k][test] = model.predict_proba(v[keep][test])
        for k, p in pred.items():
            np.testing.assert_allclose(p[r < n].sum(1), 1)
            for group, m in dict(all=r >= 0, rifle=rifle, active=rifle & burst, other_rifle=rifle & ~burst).items():
                mask = m & (r < n)
                delta = pool(m[:, None] * (p - pred["all"]))[:n]
                win = (ref + 0.5 * (delta * slope).sum(1)).clip(0, 1)
                err = (p[mask] - truth[mask]) ** 2
                rows.append(
                    dict(
                        split=split,
                        model=k,
                        group=group,
                        shooters=mask.sum(),
                        transfer=truth[mask, 1].sum(),
                        reply=truth[mask, 2].sum(),
                        tie=tie[mask].sum(),
                        race=err.sum(1).mean(),
                        transfer_brier=err[:, 1].mean(),
                        reply_brier=err[:, 2].mean(),
                        win_brier=w @ (win - y) ** 2,
                        ece=score(win, y, w)["ece"],
                        **interval(dev, w, (ref - y) ** 2 - (win - y) ** 2),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "sprayrace.csv", index=False)


if __name__ == "__main__":
    main()
