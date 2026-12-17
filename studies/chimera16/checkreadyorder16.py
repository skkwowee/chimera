"""Separate changes to the number of eliminations from changes in which sides lose players."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights


def decompose(base, new):
    count = base.copy()
    sides = new.copy()
    for idx in ([0], [1, 2], [3, 4, 5, 6], [7]):
        before = base[:, idx].sum(1, keepdims=True)
        after = new[:, idx].sum(1, keepdims=True)
        np.testing.assert_array_equal(before > 0, after > 0)
        count[:, idx] *= after / before.clip(min=1e-30)
        sides[:, idx] *= before / after.clip(min=1e-30)
    return count, sides


def main():
    dev, _, _ = load_forecasts()
    w = weights(dev)
    y = dev.win.to_numpy()
    target = np.eye(8)[sequence()[: len(dev)]]
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        data = dict(np.load(OUT / f"readyorder-{split}-local.npz"))
        data["previous"] = old["prob"]
        data["volume"], data["sides"] = decompose(old["prob"], data["matched"])
        p = {"inc": old["inc"], "direct": np.load(OUT / f"readywin-{split}-local.npz")["mix_person"]}
        for name, q in data.items():
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-10)
            p[name] = np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1)
        np.testing.assert_allclose(p["previous"], old["behavior"], atol=1e-12)
        for key, ref in [(k, "previous") for k in ("counts", "matched", "volume", "sides", "direct")] + [
            ("matched", r) for r in ("counts", "peer", "inc")
        ]:
            for task in ("winner", "sequence"):
                if task == "sequence":
                    if key not in data or ref not in data:
                        continue
                    a, b = [((data[k] - target) ** 2).sum(1) for k in (ref, key)]
                    extra = {}
                else:
                    a, b = [(p[k] - y) ** 2 for k in (ref, key)]
                    extra = dict(ece=score(p[key], y, w)["ece"])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        recipe=key,
                        control=ref,
                        brier=w @ b,
                        reference=w @ a,
                        **interval(dev, w, a - b),
                        **extra,
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "readyorder.csv", index=False)


if __name__ == "__main__":
    main()
