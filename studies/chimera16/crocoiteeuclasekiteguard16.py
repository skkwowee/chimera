"""Potential retrievers and teammates covering the particular defender threatening them."""

import numpy as np
from crocoiteeuclaseirischase16 import OUT, SPLITS, data, degrees, fit, inputs, rotate, torch
from crocoiteeuclasekiteray16 import FILE as RAY

FILE = OUT / "crocoiteeuclasekiteguard-local.npz"


def links(x, visible, live):
    aim = np.exp(-degrees(x) / 35)
    ready = (x[:, :, 14] <= 0) & live
    return aim * visible * ready[:, :, None] * live[:, None, :]


def teammate(a):
    return (a[:, None, :, :] * (1 - np.eye(5))[None, :, :, None]).max(2)


def guard(x, v, zone, live, point):
    ext = np.zeros_like(x[:, :1])
    ext[:, 0, :3] = point
    angle = degrees(np.concatenate([x, ext], axis=1))[:, :10, 10]
    ready = live & (x[:, :, 14] <= 0)
    reach = zone * np.exp(-angle / 35) * ready
    ct = reach[:, 5:]
    pair = links(x, v, live)
    support = teammate(pair[:, :5, 5:])
    threat = pair[:, 5:, :5].transpose(0, 2, 1)
    wrong = rotate(live)[:, 5:] - 5
    j = np.arange(len(x))[:, None, None]
    k = np.arange(5)[None, :, None]
    host = support[j, k, wrong[:, None, :]]

    def specific(a):
        return np.stack(
            [(a * ct[:, None]).max(2), (a * threat).max(2), (ct[:, None] * (1 - a)).max(2), (threat * (1 - a)).max(2)],
            2,
        )

    def expand(v):
        return np.broadcast_to(v[:, None], live[:, :5].shape)

    main = np.stack([reach[:, :5], expand(ct.max(1)), expand(ct.sum(1)), support.max(2), threat.max(2)], 2)
    return main, specific(support), specific(host)


def build(z, path, h, zone):
    mask, live, y, base = inputs(z, path, h)
    s = path["s"]
    i = np.searchsorted(z["off"], h)
    j = np.searchsorted(z["off"], h - 16)
    a = path["live"][:, i]
    k = h // 16 + 1

    def call(idx, fog, cloud):
        v = z["view"][s, idx - 1]
        if cloud:
            v = v | z["veil"][s, idx - 1]
        return guard(z["x"][s, idx], v, zone[:, fog, :, int(cloud)], a, path["point"])

    core, same, wrong = call(i, k, False)
    past, old, _ = call(j, k - 1, False)
    wall, dry, _ = call(i, k, True)
    contact = base["contact"]
    models = dict(
        move=base["move"],
        contact=contact,
        pooled=np.dstack([contact, core]),
        same=np.dstack([contact, core, same]),
        wrong=np.dstack([contact, core, wrong]),
        past=np.dstack([contact, past, old]),
        dry=np.dstack([contact, wall, dry]),
        change=np.dstack([contact, core, same, core - past, same - old]),
    )
    return mask, live, y, models


def main():
    b, z, d, active, path = data()
    out = {}
    with np.load(RAY) as f:
        np.testing.assert_array_equal(f["s"], path["s"])
        zone = f["view"]
    for h in (0, 16, 32):
        mask, live, y, models = build(z, path, h, zone)
        k = str(h) + "_"
        out.update({k + "ix": np.flatnonzero(mask), k + "live": live[mask], k + "y": y[mask]})
        for split in SPLITS:
            tr = b[split + "_tr"][:, active][:, mask]
            te = b[split + "_te"][:, active][:, mask]
            for name, v in models.items():
                out[k + split + "_" + name] = fit(v[mask], live[mask], y[mask], tr, te, penalty=5)
            print(h, split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
