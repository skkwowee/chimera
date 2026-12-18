"""Can two-second damage without a reply transfer from players to round forecasts?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from receiver16 import designs
from sklearn.linear_model import Ridge


def labels(live):
    # Only supervision uses events after the cutoff. Count damage taken at any
    # point in two seconds, including simultaneous hits and earlier exchanges.
    t = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:, :, :, 0]
    shot = (t > 0) & (t <= 128)
    out = shot.any(2)
    inc = shot.any(1)
    events = np.load(OUT / "outcomes-local.npz")
    death = events["when"]
    killer = events["who"]
    i = np.arange(10)
    died = (death > 0) & (death <= 128)
    kill = (killer[:, None, :] == i[None, :, None]) & died[:, None, :] & (i[:, None] // 5 != i // 5) & live[:, :, None]
    # Any enemy kill followed by one full second alive or the round ending.
    clean = kill & ((death[:, :, None] == 0) | (death[:, :, None] > death[:, None, :] + 64))
    assert not ((inc | out | died) & ~live).any()
    ticks = np.where(t > 0, t, 999)
    first = ticks.min((1, 2))
    unique = (ticks == first[:, None, None]).sum((1, 2)) == 1
    r, a, b = np.where((ticks == first[:, None, None]) & (unique & (first <= 128))[:, None, None])
    reply = ((ticks[r] <= first[r, None, None] + 64) & (i[None, :, None] // 5 == b[:, None, None] // 5)).any((1, 2))
    unanswered = np.zeros_like(shot)
    unanswered[r, a, b] = ~reply
    return dict(
        unanswered=unanswered.any(2),
        recipient=unanswered.any(1),
        damage=out,
        hurt=inc,
        free=out & ~inc,
        exposed=inc & ~out,
        kill=kill.any(2),
        death=died,
        clean=clean.any(2),
        lost=clean.any(1),
    )


def activity(h):
    fired = np.load(OUT / "fireclock-local.npz")["counts"]
    step = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1, 0]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    speed = np.linalg.norm(np.diff(h[:, -5:, :, :2], axis=1), axis=3) / 125
    yaw = abs((np.diff(h[:, -5:, :, 3], axis=1) + 180) % 360 - 180) / 90
    hp = h[:, -5:, :, 5]
    return np.dstack(
        [
            kind == 4,
            kind == 5,
            ammo.clip(0, 30) / 30,
            reload > 0,
            (hp[:, 0] - hp[:, -1]) / 100,
            *[z.transpose(0, 2, 1) for z in [fired.clip(0, 6) / 6, step > 0, speed.clip(0, 2), yaw]],
        ]
    ).astype("f")


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    w = weights(dev)
    targets = labels(live)
    y = np.stack(list(targets.values()), 2).astype("f")
    win = dev.win.to_numpy()
    self_state = activity(h)
    predicted = {}
    assert targets["unanswered"][:n].sum() == 1306
    modes = ("silent", "swapped", "gun", "motion", "nearby", "fixed", "lag", "broadcast_mean")
    for mode, active, z in designs(h, extra=True):
        if mode not in (*modes, "actual"):
            continue
        np.testing.assert_array_equal(active, live)
        x = np.dstack([self_state, z]).astype("f")
        for split in ("teams", "maps"):
            p = np.full((n, 10, y.shape[2]), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                reg = Ridge(alpha=50).fit(x[tr][live[tr]], y[tr][live[tr]])
                p[te] = reg.predict(x[te].reshape(-1, x.shape[-1])).reshape(len(te), 10, -1).clip(0, 1)
            assert np.isfinite(p).all()
            predicted[split, mode] = p * live[:n, :, None]
    players = []
    rounds = []
    for split in ("teams", "maps"):
        prior = np.load(OUT / f"conversion-{split}-local.npz")
        ref = prior["current_awp"]
        for mode in modes:
            a, b = predicted[split, mode], predicted[split, "actual"]
            for k, name in enumerate(targets):

                def loss(z, k=k):
                    return ((z[:, :, k] - y[:n, :, k]) ** 2).sum(1) / live[:n].sum(1)

                players.append(
                    dict(
                        split=split,
                        baseline=mode,
                        label=name,
                        base=w @ loss(a),
                        brier=w @ loss(b),
                        **interval(dev, w, loss(a) - loss(b)),
                    )
                )
            delta = b - a
            net = delta[:, :5].sum(1) - delta[:, 5:].sum(1)
            for k in range(0, len(targets), 2):
                shift = 0.125 * (net[:, k] - net[:, k + 1])
                pred = np.clip(ref + shift, 0, 1)
                loss = (win - pred) ** 2
                rounds.append(
                    dict(
                        split=split,
                        baseline=mode,
                        label=list(targets)[k],
                        brier=w @ loss,
                        ece=score(pred, win, w)["ece"],
                        vs_incumbent=w @ ((prior["ref"] - win) ** 2 - loss),
                        **interval(dev, w, (ref - win) ** 2 - loss),
                    )
                )
    pd.DataFrame(players).to_csv(OUT / "cleanimpact.csv", index=False)
    pd.DataFrame(rounds).to_csv(OUT / "cleanwin.csv", index=False)


if __name__ == "__main__":
    main()
