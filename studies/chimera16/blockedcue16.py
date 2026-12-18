"""Forecast damage after a possible auditory cue on otherwise open sightlines."""

import numpy as np
import pandas as pd
from cleanimpact16 import activity, labels
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from receiver16 import designs
from sklearn.linear_model import Ridge
from social16 import peer_index


def data(h):
    _, live, z = next(designs(h))
    base = np.dstack([z, activity(h)]).astype("f")
    g = np.load(OUT / "pastview-local.npz")
    smoke = g["smoke"]
    g_possible = g["possible"]
    flash = g["flash"]
    potential = g["view"] & np.load(OUT / "sightpast-local.npy", mmap_mode="r").any(-1)
    np.testing.assert_array_equal(potential & ~smoke & (flash[:, :, :, None] <= 0), g["possible"])
    step = np.load(OUT / "demosound-local.npz")["events"][:, :, :, 1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"] > 0
    side = np.arange(10) // 5
    enemy = (side[:, None] != side) & live[:, :, None] & live[:, None, :]
    perm = peer_index(live)
    rows = []
    for t in (-3, -2):
        x = h[:, t]
        e = step[:, t]
        lag = e[:, None, :, 1:2] / 32
        pos = x[:, :, None, :3] * (1 - lag) + h[:, t - 1, :, None, :3] * lag
        foot = (e[:, None, :, 0] > 0) & (np.linalg.norm(pos - e[:, None, :, 3:], axis=3) <= e[:, None, :, 2])
        delta = x[:, None, :, :3] - x[:, :, None, :3]
        shot = fire[:, t, None, :] & (np.linalg.norm(delta, axis=3) < 1500)
        src = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))

        def angle(at, src=src):
            return abs((h[:, at, :, None, 3] - src + 180) % 360 - 180)

        def react(k, t=t):
            return (angle(t + k - 1) - angle(t + k) > 10, fire[:, t + k, :, None])

        opened = potential[:, t] & enemy
        impaired = opened & (smoke[:, t] | (flash[:, t, :, None] > 0))
        sight = opened & ~impaired
        cue = foot | shot
        wrong = np.take_along_axis(cue, perm[:, None, :], axis=2)

        def pack(*conditions):
            return np.stack([a.any(2) for a in conditions], 2)

        state = pack(
            opened,
            sight,
            opened & smoke[:, t],
            opened & (flash[:, t, :, None] > 0),
            sight & cue,
            impaired & foot,
            impaired & shot,
        )
        row = dict(state=state)
        for key, link, k in [
            ("reply", impaired & cue, 1),
            ("smoke", impaired & cue & smoke[:, t], 1),
            ("flash", impaired & cue & (flash[:, t, :, None] > 0), 1),
            ("step", impaired & foot, 1),
            ("gun", impaired & shot, 1),
            ("no_cue", impaired & ~cue, 1),
            ("hidden", impaired & cue & ~g_possible[:, t - 1] & ~g_possible[:, t + 1], 1),
            ("wrong", impaired & wrong, 1),
            ("prior", impaired & cue, -1),
            ("clear", sight & cue, 1),
        ]:
            turn, fired = react(k)
            row[key] = pack(link & turn, link & fired, link & turn & fired)
        rows.append(row)
    combined = {k: np.maximum(rows[0][k], rows[1][k]) for k in rows[0]}
    state = np.dstack([base, combined["state"]])
    out = dict(base=base, state=state)
    out.update({k: np.dstack([state, v]) for k, v in combined.items() if k != "state"})
    return live, out


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    live, models = data(h)
    pd.DataFrame(
        [
            dict(model=k, slots=z[:n, :, -3:].any(2).sum(), windows=z[:n, :, -3:].any((1, 2)).sum())
            for k, z in models.items()
            if k not in ("base", "state")
        ]
    ).to_csv(OUT / "blockedcount.csv", index=False)
    truth = labels(live)
    y = np.stack([truth[k] for k in ["damage", "hurt"]], 2).astype("f")
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        win = dev.win.to_numpy()
        raw = {}
        for k, x in models.items():
            p = np.full((n, 10, 2), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                fit = Ridge(alpha=50).fit(x[tr][live[tr]], y[tr][live[tr]])
                p[te] = fit.predict(x[te].reshape(-1, x.shape[-1])).clip(0, 1).reshape(len(te), 10, 2)
            assert np.isfinite(p).all()
            p *= live[:n, :, None]
            net = p[:, :, 0] - p[:, :, 1]
            balance = net[:, :5].sum(1) - net[:, 5:].sum(1)
            mse = ((p - y[:n]) ** 2).sum(1) / live[:n].sum(1, keepdims=True)
            raw[k] = mse, balance
            ctrl = "base" if k in ("base", "state") else "state"
            m, b = raw[ctrl]
            q = (ref + 0.125 * (balance - b)).clip(0, 1)
            for task, loss, gain in [
                ("damage", mse[:, 0], m[:, 0] - mse[:, 0]),
                ("hurt", mse[:, 1], m[:, 1] - mse[:, 1]),
                ("winner", (q - win) ** 2, (ref - win) ** 2 - (q - win) ** 2),
            ]:
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=k,
                        control=ctrl,
                        brier=w @ loss,
                        ece=score(q, win, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, gain),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "blockedcue.csv", index=False)


if __name__ == "__main__":
    main()
