"""Project simultaneous angles on a common movement path for each possible first victim."""

import numpy as np
import pandas as pd
import torch
from competition16 import degrees
from firstrike16 import fit
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from replyedge16 import J, labels


def build(h):
    s = h[:, -1]
    live = s[:, :, 5] > 0
    victim = np.arange(10)[:, None]
    enemy = 5 * (1 - victim // 5) + np.arange(5)
    edge = enemy * 5 + victim % 5
    assert np.array_equal(J[edge], np.broadcast_to(victim, edge.shape))
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"][:, -3:]
    now = seen[:, -1, enemy, victim]
    hidden = ~now.any(2) & live
    aim = np.exp(-degrees(s)[:, enemy, victim] / 20)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[:, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].sum(1) > 0
    sound = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0].any(1)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -2:].any(1)
    speed = np.linalg.norm(s[:, :, :2] - h[:, -2, :, :2], axis=2) / 125
    near = np.exp(-np.linalg.norm(s[:, enemy, :3] - s[:, victim, :3], axis=-1) / 900) * live[:, enemy]
    boost = aim * ready[:, enemy] * live[:, enemy]
    clear = (view["flash"][:, -1, enemy] <= 0) & ~view["smoke"][:, -1, enemy, victim]
    side = np.broadcast_to(np.arange(10) // 5, live.shape)
    count = live.reshape(-1, 2, 5).sum(2)[:, np.arange(10) // 5]

    def pool(*xs):
        return np.dstack([z for x in xs for z in (x.max(2), x.sum(2))])

    state = np.dstack(
        [
            np.ones_like(speed),
            side,
            count / 5,
            live[:, enemy].sum(2) / 5,
            s[:, :, 5] / 100,
            s[:, :, 6] / 100,
            s[:, :, 7] / 5000,
            s[:, :, 13],
            ready,
            fire,
            sound,
            speed,
        ]
    )
    visible = pool(
        now,
        now * boost,
        near,
        near * boost,
        near * fire[:, enemy],
        near * sound[:, enemy],
        seen[:, :, enemy, victim].any(1),
        seen[:, -1, victim, enemy],
        hit[:, enemy, victim],
        hit[:, victim, enemy],
    )

    def paths(sign):
        # Any shooter path, but retain the three horizons and four victim paths.
        return grid[:, edge, sign].any(-2) & clear[..., None, None]

    def marg(a):
        possible = a.any((3, 4))
        freq = a.mean((3, 4), dtype="f")
        return pool(possible, possible * boost, possible * near, freq, freq * boost, freq * near)

    def common(a):
        v = a * boost[..., None, None]
        extra = v.sum(2) - v.max(2)
        z = (a & (boost[..., None, None] >= np.exp(-1))).sum(2)
        return np.dstack(
            [
                extra.max((2, 3)),
                extra.mean((2, 3)),
                extra.max(2).min(2),
                extra[:, :, 1].max(2),
                (z >= 2).mean((2, 3)),
                (z >= 2).any((2, 3)),
            ]
        )

    a = paths(0)
    shift = a.copy()
    for k in range(5):
        shift[:, :, k] = np.roll(a[:, :, k], k, axis=2)
    assert np.array_equal(a.sum(3), shift.sum(3))
    base = np.dstack([state, visible])
    m = np.dstack([base, marg(a)])
    return (
        live,
        hidden,
        dict(
            state=base,
            separate=m,
            joint=np.dstack([m, common(a)]),
            shift=np.dstack([m, common(shift)]),
            reverse=np.dstack([m, common(paths(1))]),
        ),
    )


def victims(p):
    return np.column_stack([p[:, :50][:, k == J].sum(1) for k in range(10)] + [p[:, -1]])


def side(p):
    return np.c_[p[:, -1], p[:, 5:10].sum(1), p[:, :5].sum(1)]


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    live, hidden, x = build(h)
    y = victims(labels(live)[0]).astype(float)
    target = torch.as_tensor(y, dtype=torch.float32, device="cuda")
    valid = torch.as_tensor(live, device="cuda")
    rows = []
    for split in ("maps", "teams"):
        old = np.load(OUT / f"replyduel-{split}-local.npz")
        pred = dict(duel=victims(old["duel"]))
        for key, z in x.items():
            data = torch.as_tensor(z, dtype=torch.float32, device="cuda")
            q = np.full((n, 11), np.nan)
            for _, _, a, b in folds(d, split == "maps"):
                if len(b):
                    q[b] = fit(data, valid, target, a.copy(), b.copy())
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-5)
            pred[key] = q
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        np.savez(OUT / f"angleloss-{split}-local.npz", **pred)
        for model, key in [("joint", k) for k in ("state", "separate", "shift", "reverse", "duel")] + [
            ("separate", "state"),
            ("separate", "duel"),
        ]:
            u, v = pred[key], pred[model]

            def unseen(p):
                return (p[:, :10] * hidden[:n]).sum(1)

            adj = (ref + 0.5 * ((side(v) - side(u)) * old["value"]).sum(1)).clip(0, 1)
            for task, t, p, q in (
                ("victim", y[:n], u, v),
                ("hidden", unseen(y[:n]), unseen(u), unseen(v)),
                ("win", dev.win.to_numpy(), ref, adj),
            ):
                loss = (p - t) ** 2
                new = (q - t) ** 2
                if t.ndim == 2:
                    loss, new = loss.sum(1), new.sum(1)
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        control=key,
                        task=task,
                        events=t.sum() if t.ndim == 1 else t[:, :10].sum(),
                        baseline=w @ loss,
                        brier=w @ new,
                        ece=score(q, t, w)["ece"] if t.ndim == 1 else np.nan,
                        **interval(dev, w, loss - new),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "angleloss.csv", index=False)


if __name__ == "__main__":
    main()
