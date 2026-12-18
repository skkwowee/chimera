"""Predict which defender falls first, including no resolved CT-first loss."""

import numpy as np
from firstrike16 import angles
from hazard16 import GROUP
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import sequence
from retakeintent16 import design
from social16 import peer_index
from triad16 import fit, predict


def labels(ix):
    when = np.load(OUT / "outcomes-local.npz")["when"][ix]
    who = np.where(when > 0, when, 999).argmin(1)
    first = np.isin(sequence()[ix], GROUP[1])
    assert (who[first] >= 5).all()
    return np.eye(6)[np.where(first, who - 5, 5)]


def variants(h, ix):
    data = np.load(OUT / "approachray-local.npz")
    nav = np.load(OUT / "risknav-local.npz")
    sel = np.searchsorted(data["ix"], ix)
    np.testing.assert_array_equal(nav["ix"][sel], ix)
    x = h[ix, -1]
    live = x[..., 5] > 0
    ct = live[:, 5:]
    kit = np.load(OUT / "kits-local.npy")[ix, -1, 5:]
    dist, aim = angles(x)
    nearest = np.exp(-dist[:, :5, 5:] / 700) * live[:, :5, None]
    threat = (nearest * aim[:, :5, 5:]).max(1)
    counter = (nearest * aim[:, 5:, :5].transpose(0, 2, 1)).max(1)
    clock = np.load(DEST / "clock_local.npy")[ix]
    length = data["length"][sel]
    straight = np.linalg.norm(h[ix, -5:, 5:, :3] - clock[:, None, None, 1:], axis=3)
    move = (straight[:, 0] - straight[:, -1]).clip(-500, 500) / 500 * (clock[:, :1] >= 2)
    view = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:]
    incoming = view[:, :, :5, 5:].any(2)
    outgoing = view[:, :, 5:, :5].any(3)
    gun = np.load(OUT / "fireclock-local.npz")["counts"][ix, :, 5:]
    step = np.load(OUT / "demosound-local.npz")["events"][ix, -2:, 5:, 1, 0].any(1)
    hurt = np.load(DEST / "contact_local.npy", mmap_mode="r")[ix, -2:, :5, 5:].any((1, 2))

    def stack(*v):
        return np.stack(np.broadcast_arrays(*v), -1).astype(float)

    base = stack(
        np.ones_like(ct),
        ct.sum(1, keepdims=True) / 5,
        live[:, :5].sum(1, keepdims=True) / 5,
        clock[:, :1] / 40,
        kit,
        x[:, 5:, 5] / 100,
        x[:, 5:, 7] / 5000,
        length / 2000,
        np.exp(-length / 600),
        nearest.max(1),
        threat,
        counter,
        incoming[:, -1],
        outgoing[:, -1],
        incoming.any(1),
        outgoing.any(1),
        move,
        abs(move),
        hurt,
        gun[:, -1] > 0,
        step,
    )
    base = np.dstack([base, ct & ~data["trusted"][sel]])
    local = data["possible"][sel, :, :, 0].any(1)
    nearby = stack(*local.transpose(2, 0, 1), data["aim"][sel, :, :, 0].max((1, 3)), local.any(2) * move)
    cost = nav["cost"][sel] / 1000
    peer = peer_index(live)[:, 5:] - 5
    other = np.take_along_axis(cost[:, :, 1], peer, axis=1)

    def fields(v):
        return stack(v, v * move, v * (~incoming[:, -1]))

    short = np.dstack([base, nearby])
    variants = {
        "base": base,
        "short": short,
        "long": np.dstack([base, fields(cost[:, :, 1])]),
        "peer": np.dstack([short, fields(other)]),
    }
    for key, j in [("actual", 1), ("geometry", 0), ("turned", 2), ("fixed", 5)]:
        variants[key] = np.dstack([short, fields(cost[:, :, j])])
    return ct, variants


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix = design(h, True)[0]
    ct, models = variants(h, ix)
    y = labels(ix)
    assert not y[:, :5][~ct].any()
    for split in ("teams", "maps"):
        probs = {}
        for name, z in models.items():
            p = np.full(((ix < n).sum(), 6), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a, b = np.flatnonzero(np.isin(ix, tr)), np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                assert not np.intersect1d(a, b).size
                beta = fit(z[a], ct[a], y[a])
                p[b] = predict(z[b], ct[b], beta)
            np.testing.assert_allclose(p.sum(1), 1)
            assert p[:, :5][~ct[ix < n]].max() < 1e-10
            probs[name] = p
            print(split, name, flush=True)
        np.savez(OUT / f"navvictim-{split}-local.npz", ix=ix[ix < n], **probs)


if __name__ == "__main__":
    main()
