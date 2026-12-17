"""Which team readiness summaries survive the transfer to round prediction?"""

import numpy as np
import pandas as pd
from checkreadyorder16 import decompose
from history16 import OUT, load_forecasts
from order16 import interval, score, sequence, weights
from orderparts16 import main
from readyorder16 import builder


def variants(h, state, full):
    v = builder(h, state, full)["counts"][:, full.shape[1] :]
    return dict(
        pooled=np.column_stack([full, v.reshape(len(v), 5, 2).sum(2) / 2]),
        current=np.column_stack([full, v[:, :2]]),
        without_change=np.column_stack([full, v[:, :2], v[:, 4:]]),
        without_utility=np.column_stack([full, v[:, :6], v[:, 8:]]),
        without_reload=np.column_stack([full, v[:, :4], v[:, 6:]]),
        without_knife=np.column_stack([full, v[:, :8]]),
    )


def summarize():
    dev, _, _ = load_forecasts()
    w = weights(dev)
    y = dev.win.to_numpy()
    target = np.eye(8)[sequence()[: len(dev)]]
    rows = []
    for split in ("teams", "maps"):
        old = np.load(OUT / f"order-{split}-local.npz")
        data = dict(np.load(OUT / f"readyparts-{split}-local.npz"))
        data["counts"] = np.load(OUT / f"readyorder-{split}-local.npz")["counts"]
        data["previous"] = old["prob"]
        data["volume"], data["sides"] = decompose(data["previous"], data["counts"])
        forecasts = {"inc": old["inc"]}
        for name, q in data.items():
            forecasts[name] = np.clip(old["base"] + ((q - old["geometry"]) * old["values"]).sum(1), 0, 1)
        np.testing.assert_allclose(forecasts["previous"], old["behavior"], atol=1e-12)
        for ref in forecasts:
            if ref == "counts":
                continue
            a, b = [(forecasts[k] - y) ** 2 for k in (ref, "counts")]
            high = abs(forecasts[ref] - forecasts["counts"]) > 0.01
            rows.append(
                dict(
                    split=split,
                    control=ref,
                    reference=w @ a,
                    brier=w @ b,
                    control_ece=score(forecasts[ref], y, w)["ece"],
                    ece=score(forecasts["counts"], y, w)["ece"],
                    large=high.sum(),
                    large_gain=w[high] @ (a - b)[high],
                    control_sequence=w @ ((data[ref] - target) ** 2).sum(1) if ref in data else None,
                    **interval(dev, w, a - b),
                )
            )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(t.round(7).to_string(index=False))
    t.to_csv(OUT / "readyparts.csv", index=False)


if __name__ == "__main__":
    main(variants, "readyparts")
    summarize()
