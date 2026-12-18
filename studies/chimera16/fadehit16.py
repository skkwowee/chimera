"""Damage after late smoke crossings and estimated flash recovery."""

import numpy as np
from bearingscore16 import main as score
from firstrike16 import I, J, angles, main
from history16 import OUT
from perception16 import channels
from sightmemory16 import recipes
from social16 import peer_index


def builder(h):
    valid, models = recipes(h)
    base = models["memory"]
    del models
    smoke = np.load(OUT / "smokeage-local.npz")
    info = channels(h, True)
    np.testing.assert_array_equal(smoke["count"] > 0, info["smoke"][:, -1])
    single = smoke["count"] == 1
    age = smoke["age"] / 64
    aim = angles(h[:, -1])[1]
    old = angles(h[:, -2])[1]
    flash = np.load(OUT / "pastview-local.npz")["flash"]
    clear = flash[:, -1] <= 0
    recovered = clear & (flash[:, -3:-1] > 0).any(1)
    peer = peer_index(h[:, -1, :, 5] > 0)
    core = [base]
    extra = {k: [] for k in ("late", "early", "assigned", "rotated")}
    r = np.arange(len(h))[:, None]
    for i, j in ((I, J), (J, I)):
        eligible = single[:, i, j] & info["available"][:, -1, i, j] & clear[:, i]
        time = age[:, i, j]
        line = info["clear"][:, -1, i, j]
        regain = line & recovered[:, i]
        core.append(
            np.stack(
                [eligible, eligible * aim[:, i, j], regain, regain * aim[:, i, j], line & (flash[:, -1, i] > 0)], -1
            )
        )
        for name in extra:
            late = eligible & ((time >= 18) if name != "early" else ((time >= 13) & (time < 17)))
            cols = [late, eligible & (time < 1)]
            if name in ("assigned", "rotated"):
                a = peer[:, i] if name == "rotated" else i
                cols.extend([late * aim[r, a, j], late * old[r, a, j], regain * old[r, a, j]])
            extra[name].append(np.stack(cols, -1))
    return valid, {
        "control": np.dstack(core).astype("f"),
        **{k: np.dstack(core + cols).astype("f") for k, cols in extra.items()},
    }


if __name__ == "__main__":
    main(builder, "fadehit", horizon=320)
    score(
        "fadehit",
        "fadehit",
        [
            ("memory", "control"),
            ("control", "late"),
            ("early", "late"),
            ("late", "assigned"),
            ("rotated", "assigned"),
            ("memory", "assigned"),
        ],
    )
