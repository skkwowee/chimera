"""Hematite. Cover, damage timing and potential sight at +16.

Same eligible episodes as Garnet. Build a victim-centered fan of
40 hypothetical points and measure how much protection the victim
could reach moving either way. These static wall probes do not
establish a traversable path, exposure to an actual attacker, or
what a player knew. Integrate with fixed weights, not predictions
from held observations. Capture hit timing from friendly HP losses
only. Test history of estimated visibility at injury, +8 and +16.
Assume friendly sharing. Save no enemy coordinates or identities.
"""

import numpy as np
import pandas as pd
from garnetcue16 import OUT, annotate, build, dataset, features, markers
from garnetfate16 import data
from perception16 import frame
from recoverfield16 import rays
from refugegrid16 import read

BANK = OUT / "hematitebank-local.npz"


def load():
    z = data()
    with np.load(BANK) as f:
        for k in ("r", "v", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    return z


def history(z, d):
    b = read()
    key = pd.MultiIndex.from_arrays([b["r"], b["tick"], b["j"]])
    idx = key.get_indexer(pd.MultiIndex.from_arrays([z["r"], z["tick"], z["v"]]))
    assert idx.min() >= 0
    times = np.array([0, 8, 16])
    off = np.searchsorted(b["off"], times)
    np.testing.assert_array_equal(b["off"][off], times)
    x = b["x"][idx[:, None], off].reshape(-1, 10, 15)
    clock = (z["tick"][:, None] + times - b["start"][idx, None]).ravel() / 64
    wall, smoke = rays(d.iloc[z["r"].repeat(3)].reset_index(drop=True), x, clock)
    enemy = np.arange(10)[None, :] // 5 != np.arange(10)[:, None] // 5
    view = wall & enemy & frame(x, x[:, :, 10] > 0)[1] & (x[:, :, 14, None] <= 0) & ~smoke
    view = view.reshape(len(idx), 3, 10, 10)
    players = 5 * z["side"][:, None] + np.arange(5)
    own = view[np.arange(len(idx))[:, None], :, players]
    current = own.any(3)
    np.testing.assert_array_equal(current[:, :, 2], z["screen"])
    keep = (own[:, :, 0] & own[:, :, 2]).any(2)
    lost = (own[:, :, 0] & ~own[:, :, 2]).any(2)
    new = (~own[:, :, 0] & own[:, :, 2]).any(2)
    return np.stack([current[:, :, 0], current[:, :, 1], keep, lost, new], 2).astype("f")


def main():
    z = data()
    raw = dataset()
    t = build(raw, 16)
    for k in ("r", "tick", "v"):
        np.testing.assert_array_equal(z[k], t[k])
    annotate(t, raw, markers())
    v = features(t)
    # Only the geometry and observed incoming damage from this helper
    # enter predictors. All future annotations below are labels.
    result = {k: z[k] for k in ("r", "tick", "v")}
    result["damage"] = t["damage"].astype("f")
    result["history"] = history(z, raw[0])
    for k in ("static", "ahead", "back", "right", "pocket", "entry", "ally"):
        result["cover_" + k] = v[k].astype("f")
    for k, p in t["outcomes"].items():
        result["y_" + k] = p
    np.testing.assert_array_equal(result["y_death"], z["ending"] >= 9)
    for k in ("fatal", "again", "first", "vanish"):
        result[k] = t[k]
    print("injuries", len(t["r"]), result["history"].sum((0, 1)), flush=True)
    if BANK.exists():
        with np.load(BANK) as f:
            assert set(f) == set(result)
            for k, v in result.items():
                np.testing.assert_array_equal(f[k], v)
    else:
        np.savez(BANK, **result)


if __name__ == "__main__":
    main()
