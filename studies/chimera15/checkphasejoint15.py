"""Evaluate fixed endpoint blends with and without conditioning on game phase."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checksubstitute15 import interval
from phasejoint15 import MODES, SEEDS
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, y, m = load_forecasts()
    _, h, _, _ = development()
    on = h[: len(dev), -1, 0, 13] > 0
    selected = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    truth = np.eye(5)[y]
    w = weights(dev)
    scores = {"selected": np.broadcast_to(((selected - truth) ** 2).sum(1), (len(SEEDS) + 1, len(dev)))}
    rows = []
    for key in MODES:
        raw = np.load(DEST / f"phasejoint-{key}.npy").astype(float)
        assert raw.shape == (len(SEEDS), 3, len(dev), 5)
        p = raw.mean(1)
        q = 0.75 * selected + 0.25 * np.concatenate([p.mean(0, keepdims=True), p])
        np.testing.assert_allclose(q.sum(2), 1, atol=1e-6)
        scores[key] = ((q - truth) ** 2).sum(2)
    for label, mask in [("all", np.ones(len(dev), bool)), ("active", on), ("before", ~on)]:
        for ctrl, key in (
            [("selected", k) for k in MODES]
            + [("ordinary", "clock"), ("coarse", "clock")]
            + [("clock", k) for k in MODES[2:-1]]
            + [("peer", "route"), ("current", "route"), ("reversed", "route")]
        ):
            diff = (scores[ctrl] - scores[key]) * mask
            overall = w @ np.where(mask, scores[key][0], scores["selected"][0])
            rows.append(
                dict(
                    group=label,
                    control=ctrl,
                    recipe=key,
                    overall=overall,
                    wins=((diff[1:] @ w) > 0).sum(),
                    **interval(dev, w, diff[0]),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "phasejoint.csv", index=False)
    print(table.query("group=='active'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
