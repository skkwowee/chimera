"""Same-window comparison of CTs with and without projected route exposure.

Hidden requires no potential sight either way with any T at sampled frames.
Pair counts can repeat CTs. Attribution counts deduplicate exposed CTs, then
compare their actual credited T killer with living alternatives. The uniform
reference conditions on a live T kill, not a forecast. Five-second outcomes.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from allocate16 import design
from history16 import DEST, OUT, development, load_forecasts
from retakerisk16 import features, labels


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    np.testing.assert_array_equal(dev.win, d.win[:n])
    keep, live, kits, _, raw = design(h)
    y = labels(d, h, keep)
    x = features(h, live, kits, raw)
    clock = np.load(DEST / "clock_local.npy")
    dist = np.linalg.norm(h[:, -1, 5:, :3] - clock[:, None, 1:], axis=-1)
    advance = x["own"][..., -3] * 400
    ray = np.load(OUT / "approachray-local.npz")
    cover = np.zeros((len(d), 5, 5), bool)
    cover[ray["ix"]] = ray["possible"][:, :, :, 0].any(-1).transpose(0, 2, 1)
    route = cover.any(2)
    np.testing.assert_array_equal(route, x["full"][..., -4] > 0)
    ts = h[:, -1, :5, 5] > 0
    assert not (cover & ~ts[:, None]).any()
    # outcomes16 indexes victim by global roster slot (CT = 5 + local).
    # Credited T slots are 0..4; -1 means unattributed, never a valid index.
    out = np.load(OUT / "outcomes-local.npz")
    who = out["who"][:, 5:]
    dead = out["when"][:, 5:] > 0
    assert (who[~dead] == -1).all()
    np.testing.assert_array_equal(dead, y == 3)
    credited = (who[..., None] == np.arange(5)) & ts[:, None] & dead[..., None]
    exact = (credited & cover).any(2)
    enemy = credited.any(2)
    sight = np.load(OUT / "pastview-local.npz")["possible"]
    valid = live & keep[:, None] & (clock[:, 0, None] >= 2)
    valid[n:] = False
    rows = []
    for frames in [0, 1, 5, 9]:
        ok = valid.copy()
        if frames:
            v = sight[:, -frames:]
            ok &= ~(v[:, :, 5:, :5].any((1, 3)) | v[:, :, :5, 5:].any((1, 2)))
        for mode in ["all_exposed", "all", "distance", "kit", "motion"]:
            if mode == "all_exposed":
                a, b = np.where(ok & route)
                r, i, j = a, b, None
            else:
                if mode == "all":
                    r, i, j = np.where((ok & route)[:, :, None] & (ok & ~route)[:, None, :])
                else:
                    if mode == "distance":
                        m = abs(dist[r, i] - dist[r, j]) <= 300
                    elif mode == "kit":
                        m = kits[r, i] == kits[r, j]
                    else:
                        m = abs(advance[r, i] - advance[r, j]) <= 100
                    r, i, j = r[m], i[m], j[m]
                a, b = np.unique(np.column_stack([r, i]), axis=0).T
            count = cover[a, b].sum(1)
            available = ts[a].sum(1)
            killed = enemy[a, b]
            mixed = killed & (count < available)
            assert (count > 0).all() and (count <= available).all()
            rows.append(
                dict(
                    frames=frames,
                    match=mode,
                    windows=np.unique(r).size,
                    series=dev.series.iloc[r].nunique(),
                    pairs=len(r) if j is not None else np.nan,
                    exposed_dead=dead[r, i].sum(),
                    peer_dead=dead[r, j].sum() if j is not None else np.nan,
                    exposed_advance=(y[r, i] == 0).sum(),
                    peer_advance=(y[r, j] == 0).sum() if j is not None else np.nan,
                    unique_exposed=len(a),
                    unique_dead=dead[a, b].sum(),
                    exact=exact[a, b].sum(),
                    alternative=(killed & ~exact[a, b]).sum(),
                    unresolved=(dead[a, b] & ~killed).sum(),
                    choice=mixed.sum(),
                    choice_exact=exact[a, b][mixed].sum(),
                    choice_uniform=(count / available)[mixed].sum(),
                    single_guard_choice=(mixed & (count == 1)).sum(),
                    single_exact=(mixed & (count == 1) & exact[a, b]).sum(),
                )
            )
    frame = pd.DataFrame(rows)
    assert (frame.unique_dead == frame.exact + frame.alternative + frame.unresolved).all()
    original = pd.read_csv(Path(__file__).parent / "development" / "retakepairs.csv")
    ref = original[original.signal == "route"]
    baseline = frame[(frame.frames == 0) & (frame.match != "all_exposed")]
    np.testing.assert_array_equal(baseline[["pairs", "exposed_dead", "peer_dead"]], ref[["pairs", "dead", "peer_dead"]])
    print(frame.round(2).to_string(index=False))
    frame.to_csv(OUT / "routehidden.csv", index=False)


if __name__ == "__main__":
    main()
