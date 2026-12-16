"""Combine the two prespecified changes to disjoint probability components."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from routecontrast15 import MODES, REPEAT, adjusted
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    d, y, m = load_forecasts()
    _, h, _, _ = development()
    live = h[: len(d), -1, :, 5] > 0
    base = construct(m["candidate"])["both"]
    gate = np.load(DEST / "clockgate-teams-exact-mass.npy")
    w = weights(d)
    rows = []
    for block, prefix, modes in [("initial", "substitute", MODES), ("fresh", "routeconfirm", REPEAT)]:
        a = np.load(DEST / f"{prefix}-partial.npy")[:, :, [0, 2]].sum(2)
        p = np.load(DEST / f"{prefix}-altered.npy", mmap_mode="r")[:, :, modes.index("routes"), :10].astype(float)
        fixed = adjusted(a, p, live)["probability"]
        choices = {"intact": update(base, a), "routes": update(base, fixed)}
        for key, src in [("clock", "intact"), ("both", "routes")]:
            q = choices[src].copy()
            q[:, :3] *= gate[:, :3].sum(1, keepdims=True) / q[:, :3].sum(1, keepdims=True)
            q[:, 3:] = gate[:, 3:]
            np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
            choices[key] = q
        if block == "initial":
            np.testing.assert_allclose(choices["clock"], gate, atol=1e-6)
        scores = {k: ((v - np.eye(5)[y]) ** 2).sum(1) for k, v in choices.items()}
        for ctrl, key in [
            ("intact", "clock"),
            ("intact", "routes"),
            ("intact", "both"),
            ("clock", "both"),
            ("routes", "both"),
        ]:
            diff = scores[ctrl] - scores[key]
            ratio = (choices[key][np.arange(len(y)), y] + 1e-12) / (choices[ctrl][np.arange(len(y)), y] + 1e-12)
            rows.append(
                dict(
                    block=block,
                    control=ctrl,
                    recipe=key,
                    reference=w @ scores[ctrl],
                    brier=w @ scores[key],
                    log_gain=w @ np.log(ratio),
                    **interval(d, w, diff),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "joinclock.csv", index=False)


if __name__ == "__main__":
    main()
