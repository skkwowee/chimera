"""Does simultaneous projected exposure change which team loses players first?"""

import numpy as np
from history16 import DEST, OUT
from orderparts16 import main
from readyorder16 import builder as ready
from social16 import peer_index


def geometry(h):
    route = np.load(OUT / "approachray-local.npz")
    ix = route["ix"]
    np.testing.assert_array_equal(ix, np.flatnonzero(h[:, -1, 0, 13] > 0))
    pts = np.load(OUT / "approachpoints-local.npy")[:, :, 0]
    rays = route["possible"][:, :, :, 0]
    # Exclude samples repeated after the route terminates from synchronization tests.
    unique = np.concatenate(
        [np.ones_like(pts[:, :, :1, 0], bool), np.linalg.norm(np.diff(pts, axis=2), axis=-1) > 1], axis=2
    )
    rays = rays & unique[:, None]
    diff = h[ix, -1, :5, None, None, :2] - pts[:, None, :, :, :2]
    vec = diff / np.linalg.norm(diff, axis=-1, keepdims=True).clip(min=1)
    i, j = np.triu_indices(5, 1)
    cos = np.sum(vec[:, i] * vec[:, j], -1).clip(-1, 1)

    def overlap(v):
        common = v[:, i] & v[:, j]
        return common.any(1), np.where(common, np.arccos(cos) / np.pi, 0).max(1)

    # Random cyclic shifts among distinct samples per T-CT pair.
    size = unique.sum(-1)[:, None, :, None]
    offset = np.random.default_rng(1616).integers(0, size, size=(*rays.shape[:-1], 1))
    pos = (np.arange(3) + offset) % size
    fake = np.take_along_axis(rays, pos, axis=3) & unique[:, None]
    np.testing.assert_array_equal(fake.sum(-1), rays.sum(-1))
    return ix, route, rays, overlap(rays), overlap(fake)


def builder(h, state, full):
    base = ready(h, state, full)["counts"]
    ix, route, rays, actual, fake = geometry(h)
    clock = np.load(DEST / "clock_local.npy")[ix]
    live = h[ix, -1, :, 5] > 0
    ct = live[:, 5:]
    kit = np.load(OUT / "kits-local.npy")[ix, -1, 5:] * ct
    v = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:]
    dist = np.linalg.norm(h[ix, -3:, 5:, :3] - clock[:, None, None, 1:], axis=-1)
    close = (dist[:, 0] - dist[:, -1]).clip(-250, 250) / 250 * ct * (clock[:, :1] >= 1)
    moving = close.clip(min=0)
    near = np.exp(-route["length"] / 700) * ct
    fields = [
        clock[:, 0] / 40,
        kit.sum(1),
        near.max(1),
        near.sum(1),
        moving.sum(1),
        moving.max(1),
        (-close).clip(min=0).sum(1),
    ]
    for obs in (v[:, :, :5, 5:], v[:, :, 5:, :5]):
        fields.extend([obs[:, -1].sum((1, 2)), obs.any(1).sum((1, 2))])

    def add(x, *cols):
        extra = np.zeros((len(h), len(cols)))
        extra[ix] = np.column_stack(cols)
        return np.column_stack([x, extra])

    common = add(base, *fields)

    def aggregate(r):
        seen = r.any(3)
        return add(
            common,
            seen.sum((1, 2)),
            seen.any(1).sum(1),
            seen.any(2).sum(1),
            r.sum((1, 2, 3)) / 3,
            seen.sum(1).max(1),
            seen.sum(2).max(1),
        )

    raw = route["possible"][:, :, :, 0]
    counts = aggregate(raw)
    exposure = raw.any(3).sum(1)
    perm = peer_index(live)[:, 5:] - 5

    def assign(z):
        return add(counts, (moving * z).sum(1), (near * z).sum(1), (kit * z).sum(1))

    def sync(pair):
        overlap, angle = pair
        return add(counts, overlap.sum((1, 2)) / 3, angle.max((1, 2)), (angle.max(2) * moving).sum(1))

    return dict(
        history=common,
        route=counts,
        straight=aggregate(route["possible"][:, :, :, 1]),
        own=assign(exposure),
        swap=assign(np.take_along_axis(exposure, perm, 1)),
        sync=sync(actual),
        shift=sync(fake),
    )


if __name__ == "__main__":
    main(builder, "routeorder")
