"""Attacking possession, arrival and support, development only.

At regular preplant pauses keep the site nearest the carrier fixed,
or favor the stronger attacking concentration when the C4 is loose.
Five seconds later distinguish loose, held outside, held in range
alone or with another T, plant, CT win and T win. End states without
a plant distinguish the winner. For state 3 the escort is the closest
other live T to the focus by raw route. Ties use slot order. There
is no requirement for mutual sight, awareness or coordinated play.

The first actual pickup of an already loose C4 within 320 ticks is
a separate task. Five-second possession can differ. No pickup time,
future marker or future state is used to select the observations.
The last unresolved release is only a proxy for current location.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from history16 import OUT, development
from oaknet16 import read

FILE = OUT / "rowangrid-local.npz"


def outcomes(z):
    r = z["r"]
    valid = z["known"] & (z["site"] < 4)
    ix = np.flatnonzero(valid)
    j = np.searchsorted(r, r[ix] + 1)
    np.testing.assert_array_equal(r[j], r[ix] + 1)
    with np.load(OUT / "radargrid-local.npz") as f:
        dist = f["dist"][r[j], z["focus"][ix], -1, :, 0]
    live = z["live"]
    future = z["live"][j]
    band = np.zeros_like(live, int)
    band[ix] = np.where(future, np.searchsorted([175, 325, 475, 650], dist), 5)
    np.testing.assert_array_equal(band[ix] < 4, z["aux"][ix, :, 0])
    owner = np.zeros((len(r), 5), bool)
    owner[ix] = z["carrier"][j, :5]
    assert (owner.sum(1) <= 1).all() and not (owner & ~live[:, :5]).any()
    close = valid[:, None] & (band[:, :5] < 4)
    at = (owner & close).any(1)
    partner = close & ~owner
    held = owner.any(1)
    cover = at & partner.any(1)
    which = np.where(held, owner.argmax(1), 5)
    other = np.full(len(r), 5)
    pick = np.where(partner[ix], dist[:, :5], np.inf).argmin(1)
    other[ix] = np.where(cover[ix], pick, 5)
    state = np.where(z["site"] >= 4, z["site"], held.astype(int) + at + cover)
    assert not (cover & (which == other)).any()
    np.testing.assert_array_equal(at, np.isin(z["site"], [2, 3]))
    assert (valid | (which == 5)).all()
    print("status", np.bincount(state[z["known"]]), "ground", np.bincount(state[z["known"] & ~z["carrier"].any(1)]))
    return dict(band=band, state=state, holder=which, partner=other)


def release(z, h):
    r = z["r"]
    loose = ~z["carrier"].any(1)
    table = pd.read_pickle(OUT / "groundclock-local.pkl")
    with np.load(OUT / "leanbomb-freeze-local.npz") as f:
        early = pd.DataFrame(dict(f))
    items = pd.concat([table, early], ignore_index=True)
    idx = np.searchsorted(r, items.row)
    np.testing.assert_array_equal(r[idx], items.row)
    np.testing.assert_array_equal(np.sort(idx), np.flatnonzero(loose))
    live = z["live"]
    xyz = h[r, -1, :, :3]
    mark = (xyz * z["carrier"][:, :, None]).sum(1)
    mark[idx] = items[["x", "y", "z"]].to_numpy()
    meta = np.zeros((len(r), 3), "f")
    meta[idx] = np.c_[np.log1p(items.age), items.death, np.arange(len(idx)) < len(table)]
    with np.load(OUT / "groundguard-local.npz") as f:
        np.testing.assert_array_equal(f["ix"], table.row)
        route = f["route"]
        watch = f["sight"]
    sight = np.zeros((len(r), 10, 2), "f")
    sight[idx[: len(table)]] = watch[:, -1, :, 1:]
    line = np.linalg.norm(xyz - mark[:, None], axis=2)
    gap = line.copy()
    gap[idx[: len(table)]] = route[:, -1]

    # Held players retain their present marker for all motion probes.
    # Age and sight features exist only for a loose marker.
    def build(k):
        t = -3 if k == "stale" else -1
        here = h[r, t]
        delta = mark[:, None] - here[:, :, :3]
        before = mark[:, None] - h[r, t - 2, :, :3]
        drift = before - delta
        norm = np.linalg.norm(delta, axis=2)
        uv = delta / norm.clip(min=10)[:, :, None]
        yaw = np.deg2rad(here[:, :, 3])
        facing = uv[:, :, 0] * np.cos(yaw) + uv[:, :, 1] * np.sin(yaw)
        move = np.linalg.norm(drift, axis=2)
        align = (uv * drift).sum(2) / move.clip(min=30)
        change = (np.linalg.norm(before, axis=2) - norm) / 240
        if k != "stale":
            change[idx[: len(table)]] = (route[:, 0] - route[:, 1]) / 240
        near = np.exp(-gap / 450)
        static = np.stack(
            [
                near,
                near**2,
                np.exp(-line / 450),
                gap <= 175,
                near * loose[:, None],
                near * meta[:, 1, None],
                sight[:, :, 0],
                sight[:, :, 1],
            ],
            2,
        )
        shift = np.stack(
            [
                facing,
                align,
                change,
                move / 240,
                facing * near,
                align * near,
                change * near,
                align * loose[:, None],
                change * loose[:, None],
                change * sight[:, :, 0],
            ],
            2,
        ).clip(-1, 1)
        if k == "fixed":
            shift[:] = 0
        if k == "wrong":
            shift = shift[np.arange(len(r))[:, None], rotate(live)]
        signals = np.broadcast_to(meta[:, None], (*live.shape, 3))
        block = np.concatenate([static, shift, signals], 2) * live[:, :, None]
        assert np.isfinite(block).all()
        return block.astype("f")

    graph = {k: build(k) for k in ("main", "stale", "fixed", "wrong")}
    # Kept separate from the through-pause arrays above.
    first = np.full(len(r), 5)
    first[idx[: len(table)]] = np.load(OUT / "groundwho-local.npy")
    first[idx[len(table) :]] = np.where((early.wait > 0) & (early.wait <= 320), early.picker, 5)
    use = np.flatnonzero(first < 5)
    assert (first >= 0).all() and live[use, first[use]].all()
    print("first", len(use), len(idx))
    return dict(**graph, loose=loose, first=first, gap=gap.astype("f"))


if __name__ == "__main__":
    z = read()
    h = development()[1]
    np.savez(FILE, r=z["r"], **release(z, h), **outcomes(z))
