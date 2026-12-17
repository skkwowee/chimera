"""Score the incremental damage and winner forecasts from shot histories."""

import sys

import numpy as np
import pandas as pd
from convert16 import I, J, interval, score, weights
from firstrike16 import labels
from history16 import OUT, development, load_forecasts


def main():
    sound = "--turn" in sys.argv
    memory = "--memory" in sys.argv
    relay = "--relay" in sys.argv
    assert sum((memory, sound, relay)) <= 1
    profile = "sightrelay" if relay else "sightmemory" if memory else "soundturn" if sound else "firehit"
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    n = len(dev)
    live = h[:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    target = labels(valid, 320)[:n]
    w = weights(dev)
    y = dev.win.to_numpy()
    rows = []
    for split in ("teams", "maps"):
        q = dict(np.load(OUT / f"firehit-{split}-local.npz"))
        q.update(dict(np.load(OUT / f"firepool-{split}-local.npz")))
        q["ready"] = np.load(OUT / f"readyhit-{split}-local.npz")["ready"]
        old = np.load(OUT / f"order-{split}-local.npz")
        count = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        base = np.clip(old["base"] + ((count - old["geometry"]) * old["values"]).sum(1), 0, 1)
        z = np.load(OUT / f"reaction-{split}-local.npz")["conditional"]
        raw = np.load(OUT / f"full-{split}-events.npz")["person"].astype(float)
        effect = (raw[..., 23] - raw[:, :, 0, 24, None]).mean(0)
        value = (z[..., 1] + z[..., 3]) * effect[:, J] + z[..., 2] * effect[:, I]
        refname = "memory" if relay else "joint" if sound or memory else "ready"
        if sound:
            q.update(dict(np.load(OUT / f"soundturn-{split}-local.npz")))
        if memory or relay:
            q.update(dict(np.load(OUT / f"sightmemory-{split}-local.npz")))
        if relay:
            q.update(dict(np.load(OUT / f"sightrelay-{split}-local.npz")))
        forecasts = {}
        for name, p in q.items():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert p[:, :50][~valid[:n]].max() < 1e-8
            forecasts[name] = np.clip(base + ((p[:, :50] - q[refname][:, :50]) * value).sum(1), 0, 1)
        pairs = (
            ("actual", "ready"),
            ("actual", "peer"),
            ("team", "ready"),
            ("other", "ready"),
            ("joint", "ready"),
            ("joint", "team"),
            ("other", "peer"),
            ("other", "actual"),
        )
        if sound:
            pairs = [("prior", k) for k in ("joint", "peer", "concurrent")]
        if memory:
            pairs = [("memory", k) for k in ("joint", "peer", "reversed")]
        if relay:
            pairs = [("relay", k) for k in ("memory", "rotated", "lagged")]
            q["combined"] = q["relay"]
            forecasts["combined"] = np.clip(base + ((q["relay"][:, :50] - q["joint"][:, :50]) * value).sum(1), 0, 1)
            forecasts["joint"] = base
            pairs.append(("combined", "joint"))
        for key, ref in pairs:
            for task in ("winner", "damage"):
                if task == "damage":
                    a, b = [((q[k] - target) ** 2).sum(1) for k in (ref, key)]
                else:
                    a, b = [(forecasts[k] - y) ** 2 for k in (ref, key)]
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        control=ref,
                        recipe=key,
                        reference=w @ a,
                        brier=w @ b,
                        ece=score(forecasts[key], y, w)["ece"] if task == "winner" else None,
                        **interval(dev, w, a - b),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain)
    print(t.to_string(index=False))
    t.to_csv(OUT / f"{profile}.csv", index=False)


if __name__ == "__main__":
    main()
