"""Does the assigned responder matter at fixed predicted trade probability?"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import interval, score, weights
from pathtrade16 import C, I, J, truth


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    live = development()[1][:, -1, :, 5] > 0
    valid = live[:, I] & live[:, J]
    ok = valid[..., None] & live[:, C]
    _, _, y = truth(valid, ok)
    y = y[:n, :, :4]
    w = weights(dev)
    out = []
    for split in ("maps", "teams"):
        joint = np.load(OUT / f"fallcredit-{split}-local.npz")["joint"].reshape(n, 50, 1)
        p = np.load(OUT / f"pathtrade-{split}-local.npz")
        forward = joint * p["forward"]
        total = forward.sum(2, keepdims=True)
        binary = y.sum((1, 2))
        rate = total.sum((1, 2))
        ref = (forward - y) ** 2
        for mode in p.files:
            q = p[mode].astype(float)
            reassigned = total * q / q.sum(2, keepdims=True).clip(min=1e-30)
            np.testing.assert_allclose(reassigned.sum(2, keepdims=True), total, atol=1e-10)
            delta = ((reassigned - y) ** 2 - ref).sum((1, 2))
            if mode == "forward":
                np.testing.assert_allclose(delta, 0, atol=1e-10)
                continue
            out.append(
                dict(
                    split=split,
                    control=mode,
                    observed=w @ binary,
                    predicted=w @ rate,
                    ece=score(rate, binary, w)["ece"],
                    **interval(dev, w, delta),
                )
            )
    t = pd.DataFrame(out)
    print(t.to_string(index=False))
    t.to_csv(OUT / "tradeisolate.csv", index=False)


if __name__ == "__main__":
    main()
