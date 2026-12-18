"""Competing defender rotations toward two fixed regions, with a separate missing-followup class."""

import numpy as np
import pandas as pd
import torch
from firstrike16 import fit
from forkmix16 import inputs
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def build(d, h):
    ix, states = inputs(d, h)
    state = states["both"]
    path = np.load(OUT / "forkpath-local.npz")
    np.testing.assert_array_equal(ix, np.flatnonzero(path["source"] > 0))
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    r = np.arange(len(ix))
    c = inv.argmax(1)
    dist = path["dist"][ix, ..., 0]
    order = dist[r, :, -1, c].argsort(1)
    length = dist[r[:, None], order]
    live = h[ix, -1, :, 5] > 0
    ct = live[:, 5:]
    peer = peer_index(live)[:, 5:] - 5
    coord = length[:, :, 2, 5:]
    near = np.exp(-coord / 700)
    own = length[:, :, 2, :5]
    ts = np.exp(-own / 700) * live[:, None, :5]
    team = near * ct[:, None]

    def stack(*vs):
        return np.stack([np.broadcast_to(a, near.shape) for a in vs], -1).reshape(len(ix), 10, -1).astype("f")

    def repeat(v):
        return np.broadcast_to(v[:, None, :], (len(ix), 10, v.shape[1]))

    shared = np.c_[np.ones(len(ix)), state]
    base = np.dstack(
        [
            repeat(shared),
            stack(
                np.array([1.0, 0.0])[None, :, None],
                coord / 2000,
                near,
                near[:, ::-1],
                team.sum(2, keepdims=True),
                team.max(2, keepdims=True),
                ts.sum(2, keepdims=True),
                ts.max(2, keepdims=True),
                np.take_along_axis(ts, c[:, None, None], axis=2),
                h[ix, -1, None, 5:, 5] / 100,
                h[ix, -1, None, 5:, 7] / 5000,
            ),
        ]
    )

    def motion(t):
        step = ((length[:, :, t, 5:] - length[:, :, t + 1, 5:]) / 250).clip(-1, 1)
        speed = np.linalg.norm(h[ix, 2 * t - 3, 5:, :3] - h[ix, 2 * t - 5, 5:, :3], axis=2)[:, None] / 250
        return stack(step, step[:, ::-1], speed, step * near, speed * near, abs(step), step * ts.sum(2, keepdims=True))

    def rotate(a):
        return np.take_along_axis(a, np.concatenate([peer, peer + 5], 1)[..., None], axis=1)

    now = motion(1)
    old = motion(0)
    both = np.dstack([base, now, old])
    view = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:, 5:, :5]
    damage = np.load(DEST / "contact_local.npy", mmap_mode="r")[ix, -4:]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][ix, :, :5]
    sound = np.load(OUT / "demosound-local.npz")["events"][ix, -4:, :5, 1]
    cue = []
    for t in (0, 1):
        # Actor location and defender links refer to this one-second interval.
        a = 2 * t
        seen = view[:, a : a + 3].any(1)
        link = damage[:, a : a + 2].any(1)
        hit = link[:, 5:, :5] | link[:, :5, 5:].transpose(0, 2, 1)
        step = sound[:, a : a + 2]
        pos = h[ix, a - 4 : a - 2, 5:, :3] if t == 0 else h[ix, -2:, 5:, :3]
        oldpos = h[ix, a - 5 : a - 3, 5:, :3]
        loc = pos[:, :, :, None] + (oldpos - pos)[:, :, :, None] * step[:, :, None, :, 1:2] / 32
        gap = np.linalg.norm(loc - step[:, :, None, :, 3:], axis=-1)
        heard = ((step[:, :, None, :, 0] > 0) & (step[:, :, None, :, 2] > 0) & (gap <= step[:, :, None, :, 2])).any(1)
        shot = fire[:, a : a + 2].sum(1) > 0
        pressure = np.exp(-length[:, :, t, :5] / 700) * (h[ix, 2 * t - 5, None, :5, 5] > 0)
        fields = []
        for v in (seen, hit, heard, np.broadcast_to(shot[:, None, :], seen.shape)):
            local = np.einsum("nsi,nji->nsj", pressure, v)
            total = (pressure * v.any(1)[:, None, :]).sum(2, keepdims=True)
            fields.extend([local, total, total * near, local * near])
        cue.append(stack(*fields))
    signal = np.dstack(cue)
    models = dict(
        state=base,
        prior=np.dstack([base, old]),
        now=np.dstack([base, now]),
        motion=both,
        shuffle=np.dstack([base, rotate(now), rotate(old)]),
        cue=np.dstack([both, signal]),
        peer=np.dstack([both, rotate(signal)]),
        mirror=np.dstack([both, np.roll(signal, 5, axis=1)]),
    )
    return ix, ct, shared, models


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, shared, models = build(d, h)
    y = np.load(OUT / "splitfuture-local.npy")
    truth = np.eye(12)[y]
    # fit() pads a reference class at the end. Exchange no-shift and unlinked for fitting.
    order = np.r_[np.arange(10), 11, 10]
    target = torch.as_tensor(truth[:, order], device="cuda", dtype=torch.float32)
    valid = np.c_[live, live, np.ones(len(ix), bool)]
    assert not truth[:, :10][~valid[:, :10]].any()
    mask = torch.as_tensor(valid, device="cuda")
    test = ix[ix < len(dev)]
    n = len(test)
    win = d.win.to_numpy()[ix]
    rows = []
    for split in ("teams", "maps"):
        p = {}
        parts = [
            (np.flatnonzero(np.isin(ix, a)), np.flatnonzero(np.isin(ix, b))) for _, _, a, b in folds(d, split == "maps")
        ]
        value = np.full((n, 12), np.nan)
        group = np.eye(4)[np.r_[np.zeros(5, int), np.ones(5, int), 2, 3]]
        for a, b in parts:
            if len(b):
                reg = LogisticRegression(C=0.15, max_iter=400).fit(np.c_[shared[a], group[y[a]]], win[a])
                for j in range(12):
                    value[b, j] = reg.predict_proba(np.c_[shared[b], np.tile(group[j], (len(b), 1))])[:, 1]
        for key, v in models.items():
            x = np.zeros((len(ix), 11, v.shape[-1] + shared.shape[1]), dtype="f")
            x[:, :10, : v.shape[-1]] = v
            x[:, 10, v.shape[-1] :] = shared
            features = torch.as_tensor(x, device="cuda")
            pred = np.full((n, 12), np.nan)
            for a, b in parts:
                if len(b):
                    pred[b] = fit(features, mask, target, a, b)[:, order]
            np.testing.assert_allclose(pred.sum(1), 1, atol=1e-6)
            p[key] = pred
            print(split, key, flush=True)
        np.savez(OUT / f"splitrace-{split}-local.npz", value=value, **p)
        ref = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        for model, control in [
            ("now", "prior"),
            ("motion", "state"),
            ("motion", "shuffle"),
            ("cue", "motion"),
            ("cue", "peer"),
            ("cue", "mirror"),
        ]:
            for task in ("joint", "direction", "win"):
                f = dev.iloc[test]
                u, v, t = p[control], p[model], truth[:n]
                if task == "direction":
                    u, v, t = [a @ group for a in (u, v, t)]
                if task == "win":
                    q = ref.copy()
                    q[test] = (q[test] + 0.5 * ((v - u) * value).sum(1)).clip(0, 1)
                    u, v, t = ref, q, dev.win.to_numpy()
                    f = dev
                w = weights(f)
                a, b = (u - t) ** 2, (v - t) ** 2
                if a.ndim == 2:
                    a, b = a.sum(1), b.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=model,
                        control=control,
                        baseline=w @ a,
                        brier=w @ b,
                        ece=score(v, t, w)["ece"] if task == "win" else None,
                        **interval(f, w, a - b),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "splitrace.csv", index=False)


if __name__ == "__main__":
    main()
