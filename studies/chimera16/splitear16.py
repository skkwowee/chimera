"""Potential enemy steps among quiet sole defenders. Development only.

Shot and sight checks are separate: quiet means no recent pair sight
or damage, not silence. Future half-second views are diagnostics only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from flashstate16 import remaining
from history16 import DEST, OUT
from perception16 import frame
from sight16 import TriangleMesh, clear, rtcore_scene
from smokerays16 import render


def first_view(d, h, ids, ct):
    # Next window's pastview starts at +1s. Rebuild +0.5s for linked deaths.
    x = h[ids, 7]
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[ids, :8]
    flash = remaining(obs[..., 1])[:, -1] > 0
    mask = frame(x, obs[:, -1, :, 2] > 0)[1] & ~flash[:, :, None]
    rows = d.iloc[ids].reset_index(drop=True)
    rows.seconds = rows.seconds - 4.5
    for (series, demo), g in rows.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as z:
            mask[g] &= ~render(rows.iloc[g], x[g, None], dict(z))[:, 0].astype(bool)
    result = np.zeros((len(ids), 5), bool)
    for name, g in rows.groupby("map").indices.items():
        r, j = np.where(mask[g, ct[g], :5])
        if not len(r):
            continue
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = x[g[r], ct[g[r]]]
        b = x[g[r], j]
        eye, body, head = a[:, :3].copy(), b[:, :3].copy(), b[:, :3].copy()
        eye[:, 2] += 64 - 18 * a[:, 11]
        body[:, 2] += 45 - 14 * b[:, 11]
        head[:, 2] += 64 - 18 * b[:, 11]
        v = body - eye
        offset = np.stack([-v[:, 1], v[:, 0], np.zeros(len(r), dtype="f")], 1)
        offset *= 12 / np.linalg.norm(offset, axis=1, keepdims=True).clip(min=1)
        result[g[r], j] = np.any([clear(scene, eye, p) for p in (head, body, body + offset, body - offset)], axis=0)
        del mesh, scene, tri
    return result


def main():
    base = OUT.parent / "chimera12"
    d = pd.read_csv(base / "rows.csv")
    h = np.load(base / "history.npy", mmap_mode="r")
    ix = np.load(OUT / "splitdanger-maps-local.npz")["ix"]
    assert ix.max() < len(d)
    r = np.arange(len(ix))
    view = np.load(OUT / "pastview-local.npz")["possible"][: len(d)]
    route = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    site = route[r, :, c].argmin(1)
    live = h[ix, -1, :, 5] > 0
    local = (route[r, site, 5:] <= 750) & live[:, 5:]
    assert (local.sum(1) == 1).all()
    ct = local.argmax(1) + 5
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[ix, -4:].any(1)
    seen = view[ix, -3:].any(1)
    quiet = ~(hit | hit.swapaxes(1, 2) | seen | seen.swapaxes(1, 2))[r, ct, :5].any(1)
    data = np.load(OUT / "outcomes-local.npz")
    tick = data["when"][ix, ct]
    killer = data["who"][ix, ct]
    death = (tick > 0) & (tick <= 192)
    assert quiet.sum() == 2166 and (quiet & death).sum() == 51

    # Align +0.5 .. +3s potentially visible enemies strictly before death.
    keys = ["series", "demo", "round", "seconds"]
    ids = d.set_index(keys).index.get_indexer(
        d.iloc[ix].assign(seconds=d.seconds.to_numpy()[ix] + 5).set_index(keys).index
    )
    sel = np.flatnonzero(quiet & death & (ids >= 0))
    np.testing.assert_array_equal(h[ids[sel], 6], h[ix[sel], -1])
    early = first_view(d, h, ids[sel], ct[sel])
    sight = np.concatenate([early[:, None], view[ids[sel], :5, ct[sel], :5]], axis=1)
    valid = np.arange(1, 7) * 32 < tick[sel, None]
    unseen = np.zeros(len(ix), bool)
    unseen[sel] = ~(sight.any(2) & valid).any(1)
    no_killer = np.zeros(len(ix), bool)
    known = (killer >= 0) & (killer < 5)
    no_killer[sel] = known[sel] & ~(sight[np.arange(len(sel)), :, killer[sel].clip(0, 4)] & valid).any(1)

    # Latest recorded step per emitter per bin, source position and recorded radius.
    snd = np.load(OUT / "demosound-local.npz")
    assert snd["available"][ix].all()
    step = snd["events"][ix, -4:, :5, 1]
    lag = step[..., 1, None, None] / 32
    xyz = h[ix, -5:, 5:, :3]
    listener = xyz[:, :-1, None] * lag + xyz[:, 1:, None] * (1 - lag)
    dist = np.linalg.norm(step[..., None, 3:] - listener, axis=-1)
    emitted = (step[..., 0] > 0) & live[:, None, :5]
    reach = (dist <= step[..., 2, None]) & emitted[..., None] & live[:, None, None, 5:]
    nearest = np.where(live[:, :5], np.linalg.norm(h[ix, -1, :5, :3] - h[ix, -1, ct, :3][:, None], axis=2), np.inf).min(
        1
    )
    maps = d["map"].to_numpy()[ix]
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[ix]
    speed = np.linalg.norm(h[ix, -1, :5, :3] - h[ix, -3, :5, :3], axis=-1)
    closest = np.where(
        live[:, :5], np.linalg.norm(h[ix, -1, :5, :3] - h[ix, -1, ct, :3][:, None], axis=2), np.inf
    ).argmin(1)
    pace = speed[r, closest]
    rows = []
    for seconds in [1, 2]:
        active = reach[:, -2 * seconds :].any(1)
        direct = active[r, :, ct - 5]
        own = direct.any(1)
        peer = (active & ~local[:, None]).any((1, 2))
        source = direct[r, killer.clip(0, 4)] & known
        # Greedy one-to-one pairs without replacement, using only pre-cut state.
        a = np.flatnonzero(quiet & own)
        b = np.flatnonzero(quiet & ~own)
        gap = abs(nearest[a, None] - nearest[b])
        dv = abs(pace[a, None] - pace[b])
        u, v = np.where((maps[a, None] == maps[b]) & (rounds[a, None] != rounds[b]) & (gap <= 100) & (dv <= 50))
        paired = np.zeros(len(ix), bool)
        for k in np.argsort(gap[u, v] / 100 + dv[u, v] / 50):
            first, second = a[u[k]], b[v[k]]
            if not paired[first] and not paired[second]:
                paired[first] = paired[second] = True
        assert (paired & own).sum() == (paired & ~own).sum()
        for cohort, group in dict(
            matched=paired, all=quiet, close=quiet & (nearest < 1000), far=quiet & (nearest >= 1000)
        ).items():
            for name, mask in dict(
                total=r >= 0,
                only=own & ~peer,
                both=own & peer,
                peer=peer & ~own,
                neither=~peer & ~own,
                direct=own,
                absent=~own,
            ).items():
                m = group & mask
                lost = m & death
                rows.append(
                    dict(
                        seconds=seconds,
                        cohort=cohort,
                        sound=name,
                        windows=m.sum(),
                        deaths=lost.sum(),
                        rate=lost.sum() / m.sum() if m.any() else np.nan,
                        linked=(m & (ids >= 0)).sum(),
                        linked_deaths=(lost & (ids >= 0)).sum(),
                        no_sample=(lost & (ids >= 0) & (tick <= 32)).sum(),
                        no_sight=(m & unseen).sum(),
                        no_killer_sight=(m & no_killer).sum(),
                        killer_in_range=(lost & source).sum(),
                        mean_pace=pace[m].mean() if m.any() else np.nan,
                        mean_nearest=nearest[m].mean() if m.any() else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "splitear.csv", index=False)
    print(table[(table.seconds == 2) | (table.cohort == "all")].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
