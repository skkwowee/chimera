"""Choose cyclic motion swaps according to similarity of the current positions."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from fixedmotion15 import MODES
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def costs(h):
    p = h[:, -1, :, :3].astype(float) / 1000
    gaps = np.linalg.norm(p[:, :, None] - p[:, None], axis=-1)
    team = np.arange(10) // 5
    same = team[:, None] == team[None, :]
    mate = np.where(same & ~np.eye(10, dtype=bool), gaps, np.inf).min(2)
    rival = np.where(~same, gaps, np.inf).min(2)
    features = np.concatenate([p, np.stack([mate, rival], -1)], -1).reshape(len(h), 2, 5, 5)
    error = np.stack([np.linalg.norm(features - np.roll(features, -k, 2), axis=-1).mean(2) for k in range(1, 5)])
    np.testing.assert_allclose(error, error[::-1], atol=1e-12)
    return error


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, groups = windows(dev, h)
    rows = []
    for subset in ["ten", "quiet"]:
        keep = groups[subset]
        ix = np.flatnonzero(keep)
        assert (h[ix, -1, :, 5] > 0).all()
        frame = dev[keep]
        y = frame.win.to_numpy()
        w = weights(frame)
        cost = costs(h[ix])
        for split, prefix in [("teams", "fixedmotion"), ("maps", "fixedmotionmaps")]:
            ref = np.load(DEST / f"{prefix}-moving.npy").mean(0)[keep]
            changes = np.load(DEST / f"{prefix}-swaps.npy").astype(float).mean(0)
            for side in ("all", "t", "ct"):
                distance = cost.mean(2) if side == "all" else cost[:, :, int(side == "ct")]
                q = changes[MODES.index(side)][:, keep]
                # Both directions in a reciprocal pair have the same distance.
                cheap = distance[0] <= distance[1]
                pick = np.stack([cheap, ~cheap, ~cheap, cheap])
                assert (pick.sum(0) == 2).all()
                full = ((q - y) ** 2).mean(0)
                before = (ref - y) ** 2
                losses = []
                for rule, mask in [("near", pick), ("far", ~pick)]:
                    loss = (((q - y) ** 2) * mask).sum(0) / 2
                    losses.append(loss)
                    diff = loss - before
                    rows.append(
                        dict(
                            split=split,
                            subset=subset,
                            side=side,
                            rule=rule,
                            windows=len(frame),
                            distance=w @ ((distance * mask).sum(0) / 2),
                            absolute=w @ ((np.abs(q - ref) * mask).sum(0) / 2),
                            original=w @ before,
                            altered=w @ loss,
                            **interval(frame, w, diff),
                        )
                    )
                np.testing.assert_allclose(np.mean(losses, axis=0), full, atol=1e-12)
                assert rows[-1]["distance"] >= rows[-2]["distance"]
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "swapmatch.csv", index=False)
    print(table[table.side == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
