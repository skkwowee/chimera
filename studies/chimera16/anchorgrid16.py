"""Join future development rosters to their exact plant tick or +15s.

Each planted round supplies exactly three earlier pauses. A plant by
+15 takes precedence even when the round ends before +15. With neither
a plant nor a round end use the regular +15s sample. Exclude absent
samples from future-state fitting and score every pause for round odds.
No future positions, flags or plant times enter preplant features.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from passagegrid16 import read


def labels():
    with np.load(OUT / "anchorgrid-local.npz") as f:
        return dict(f)


def group(x):
    return x.reshape(-1, 2, 5).sum(2)


def future(d, h, t):
    r = t["r"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    pos = pd.MultiIndex.from_arrays([rd, sec])
    later = pos.get_indexer(pd.MultiIndex.from_arrays([rd[r], sec[r] + 15]))
    plant = t["delay"] <= 15
    cont = t["y15"] == 0
    assert not (plant & cont).any()
    keep = cont & (later >= 0)
    assert not h[later[keep], -1, :, 13].any()
    raw = np.zeros((len(r), 10, 8))
    raw[keep] = h[later[keep], -1, :, :8]
    kits = np.zeros((len(r), 10), bool)
    kits[keep] = np.load(OUT / "kits-local.npy", mmap_mode="r")[later[keep], -1]
    near = np.zeros((len(r), 10), bool)
    wait = np.full(len(r), -1.0)
    late = np.zeros((len(r), 10), bool)
    with (
        np.load(OUT / "fusefield-local.npz") as f,
        np.load(OUT / "fuseclock-local.npz") as b,
        np.load(OUT / "fuselabel-local.npz") as k,
    ):
        ix = pd.Index(rd[f["r"]]).get_indexer(rd[r[plant]])
        np.testing.assert_array_equal(np.bincount(ix), np.full(len(f["r"]), 3))
        for z in [b, k]:
            np.testing.assert_array_equal([z["r"], z["tick"]], [f["r"], f["tick"]])
        np.testing.assert_array_equal(f["clock"][ix], sec[r[plant]] + t["delay"][plant])
        np.testing.assert_array_equal(b["end"][ix] + 64 * t["delay"][plant], t["remaining"][plant])
        raw[plant] = f["x"][ix, -1, :, :8]
        kits[plant] = f["kit"][ix]
        near[plant] = f["route"][ix, -1] <= 1200
        wait[plant] = b["wait"][ix] / 64
        np.testing.assert_array_equal(b["completed"][ix], ~t["win"][plant].astype(bool))
        late[plant] = (k["first"][ix] > 0) & (k["first"][ix] <= 640)
    valid = keep | plant
    alive = raw[:, :, 5] > 0
    before = h[r, -1, :, 5] > 0
    assert not (alive & ~before).any()
    assert (group(alive)[valid] > 0).all()
    assert not (late & ~alive).any()
    near &= alive
    kits &= alive
    assert not (plant & (wait < 0) & (t["win"] == 0)).any()
    return dict(
        r=r,
        valid=valid,
        cont=cont,
        plant=plant,
        before=before,
        alive=alive,
        near=near,
        wait=wait,
        late=late,
        kit=kits,
        hp=raw[:, :, 5] / 100,
        gear=raw[:, :, 7] / 5000,
    )


def main():
    d, h, _, _ = development()
    t = read()
    z = future(d, h, t)
    np.savez(OUT / "anchorgrid-local.npz", **z)
    count = group(z["alive"])
    loss = group(z["before"]) - count
    near = group(z["near"])
    starts = z["wait"] >= 0
    rows = []
    for tag, mask in dict(
        live=z["cont"],
        plant=z["plant"],
        soon=t["delay"] <= 5,
        middle=(t["delay"] > 5) & (t["delay"] <= 10),
        far=z["plant"] & (t["delay"] > 10),
    ).items():
        for sub, take in dict(
            all=mask,
            more=count[:, 0] > count[:, 1],
            less=count[:, 0] < count[:, 1],
            equal=count[:, 0] == count[:, 1],
            far_ct=near[:, 1] == 0,
            close_ct=near[:, 1] > 0,
            alone=near[:, 0] == 1,
            paired=near[:, 0] >= 2,
        ).items():
            if tag == "live" and sub in ("far_ct", "close_ct", "alone", "paired"):
                continue
            use = mask & z["valid"] & take
            if not use.any():
                continue
            rows.append(
                dict(
                    scope=tag,
                    sub=sub,
                    n=use.sum(),
                    absent=(mask & ~z["valid"]).sum(),
                    lost_t=loss[use, 0].mean(),
                    lost_ct=loss[use, 1].mean(),
                    lost_any=(loss[use].sum(1) > 0).mean(),
                    t=count[use, 0].mean(),
                    ct=count[use, 1].mean(),
                    touch=starts[use].mean() if tag != "live" else np.nan,
                    win=t["win"][use].mean(),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anchorgrid.csv", index=False)
    print(df.query("scope=='soon' or sub=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
