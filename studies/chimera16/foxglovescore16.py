"""Foxglove. Time-separated motion and combat scoring.

Primary comparison trained with the same full inputs.
Joint motion and subsequent damage, gun kill and death vs separate
heads on the active nonkiller panel. Grade momentum features against
the same position history and test how much is the known entry gate.
The gated refit compares speed features holding entry class fixed.
Fast is >=120 u/s before the pause. Low speed end below 70 u/s.
Redirect means >60 degrees between the two 125 ms displacement vectors.
"""

import numpy as np
import pandas as pd
from dahliagrid16 import grid
from elderberryscore16 import bootstrap, brier, compare, development, panels
from foxglovemask16 import path as gated
from foxglovenet16 import MAIN, OUT, SPLITS, TEST, load, path


def read(z, s, key):
    gate = key in ("basic", "gated")
    with np.load((gated if gate else path)(s, key)) as f:
        i = f["idx"]
        np.testing.assert_array_equal(i, np.flatnonzero(z["active"] & z["test"][s].any(0)))
        np.testing.assert_array_equal(z["kills"][i], f["kills"])
        p = f["pred"].astype(float)
    q = p[:, :440].reshape(-1, 10, 44)
    joint = q[:, :, :32].reshape(-1, 10, 4, 8)
    return i, dict(
        joint=joint,
        move=joint.sum(-1),
        state=joint.sum(-2),
        aim=q[:, :, 32:38],
        first=q[:, :, 38:41],
        hp=q[:, :, 41],
        frag=q[:, :, 42],
        lost=q[:, :, 43],
        win=p[:, 440],
    )


def grade(z, v, i, p, gate=False):
    move = v["move"][i]
    drive = v["drive"][i]
    e = v["endstate"][i]
    fate = np.where(move < 4, e, 8)
    name = np.where(move < 4, 8 * move + e, 32)
    hit = fate % 2 == 1
    secure = (fate == 2) | (fate == 3)
    joint = p["joint"]
    m = p["move"]
    state = p["state"]
    invalid = np.where(drive, m[:, :, 3], m[:, :, 1:3].sum(2))
    if gate:
        assert not invalid.any()
    # Remove structurally impossible mass and normalize with the null.
    allowed = np.stack([np.ones_like(drive), drive, drive, ~drive], -1)
    corrected = joint * allowed[..., None] / (1 - invalid[..., None, None]).clip(1e-9)
    return dict(
        full=brier(joint, name),
        corrected=brier(corrected, name),
        invalid=invalid,
        motion=brier(m, move),
        fate=brier(state, fate),
        slow=(m[:, :, 0] - (move == 0)) ** 2,
        redirect=(m[:, :, 2] - (move == 2)) ** 2,
        hit=(state[:, :, 1::2].sum(-1) - hit) ** 2,
        safe=(state[:, :, 2:4].sum(-1) - secure) ** 2,
        slowhit=(joint[:, :, 0, 1::2].sum(-1) - ((move == 0) & hit)) ** 2,
        slowsafe=(joint[:, :, 0, 2:4].sum(-1) - ((move == 0) & secure)) ** 2,
        kill=(p["frag"] - (z["frag"][i] <= 128)) ** 2,
        death=(p["lost"] - (z["lost"][i] <= 128)) ** 2,
        next=brier(p["first"], v["first"][i], False),
        aim=brier(p["aim"], v["aim"][i], False),
        win=np.broadcast_to(((p["win"] - z["frame"].win.to_numpy()[i]) ** 2)[:, None], e.shape),
    )


def main():
    d = development()[0]
    z, v = load()
    x = grid(z)
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "chain")
        groups = list(panels(d, z, i))
        other = z["live"][i] & (np.arange(10) != z["i"][i, None])
        mask = other & v["drive"][i]
        idx = np.flatnonzero(mask.any(1))
        masks = mask[idx]
        groups.append(("fast", idx, masks / masks.sum(1, keepdims=True), bootstrap(d, z["r"][i[idx]])))
        # Sensitivity to missing positions. This panel is for scoring
        # only and cannot select replay calls using future information.
        reliable = (x[i, :4, :, 5] > 0).all(1) & ((x[i, 6, :, 5] > 0) | (x[i, 7, :, 5] <= 0))
        for name, flags in [("complete", other & reliable), ("moving_complete", mask & reliable)]:
            k = np.flatnonzero(flags.any(1))
            w = flags[k] / flags[k].sum(1, keepdims=True)
            groups.append((name, k, w, bootstrap(d, z["r"][i[k]])))
        for model, refs in [
            ("chain", MAIN[1:] + (TEST if s == "strict" else ())),
            ("gated", ("basic", "chain", "plain")),
        ]:
            a = grade(z, v, i, read(z, s, model)[1], model == "gated")
            for key in refs:
                q = grade(z, v, i, read(z, s, key)[1], key == "basic")
                block = []
                compare(
                    s,
                    key,
                    a,
                    q,
                    groups,
                    block,
                    ("full", "corrected", "motion", "slow", "redirect", "slowhit", "safe", "hit"),
                )
                rows.extend(dict(model=model, **r) for r in block)
    pd.DataFrame(rows).to_csv(OUT / "foxglovescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
