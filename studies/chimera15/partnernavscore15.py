"""Score graph-neighbour predictions on unchanged rosters and ambiguous locations."""

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from partner15 import targets
from partnerpath15 import geometry
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main():
    from features14 import development

    dev, _, _ = load_forecasts()
    n = len(dev)
    d, h, r, _ = development()
    route = geometry(d, h, r)[:n, 0]
    first, groups = windows(dev, h)
    prev = np.where(first >= 0, first[first], -1)
    eligible, now, t = targets(h[:n], prev, route)
    xyz = h[:n, -1, :, :3]
    gap = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=-1)
    direct = np.where(eligible, gap[:, None], np.inf).argmin(-1)
    stable = np.zeros(n, bool)
    end = np.flatnonzero(prev >= 0)
    live = h[:n, -1, :, 5] > 0
    stable[prev[end]] = (live[prev[end]] == live[end]).all(1)
    rows = []
    for suffix in ("", "maps"):
        pred = {
            k: np.load(DEST / f"partnernav{suffix}-local-{k}.npy") for k in ("moving", "frozen", "current", "direct")
        }
        pred["tree"] = np.load(DEST / f"partnerwalk2{suffix}-local-route.npy")
        for side, label in enumerate(("team", "opponents")):
            valid = (t[:, side] >= 0) & stable[:, None]
            disagreement = direct[:, side] != now[:, side]
            losses = {}
            for k, p in pred.items():
                q = p[:, side]
                np.testing.assert_allclose(q[valid].sum(-1), 1, atol=1e-6)
                assert (q[valid][~eligible[:, side][valid]] == 0).all()
                losses[k] = ((q - np.eye(10)[t[:, side].clip(min=0)]) ** 2).sum(-1)
            for group, mask in dict(
                stable=valid, disagree=valid & disagreement, quiet=valid & groups["quiet"][:, None]
            ).items():
                count = mask.sum(1)
                ix = count > 0
                frame = dev[ix]
                w = weights(frame)
                scores = {k: (v * mask).sum(1)[ix] / count[ix] for k, v in losses.items()}
                for key in ("direct", "frozen", "current", "tree"):
                    old, new = scores[key], scores["moving"]
                    rows.append(
                        dict(
                            split=suffix or "teams",
                            side=label,
                            group=group,
                            control=key,
                            windows=len(frame),
                            players=count.sum(),
                            reference=w @ old,
                            brier=w @ new,
                            **interval(frame, w, old - new),
                        )
                    )
    table = pd.DataFrame(rows)
    trees = pd.read_csv(DEST / "partnerwalk.csv")
    for row in table.query("control=='tree' and group!='quiet'").itertuples():
        a = trees[
            (trees.split == row.split) & (trees.seconds == 10) & (trees.side == row.side) & (trees.group == row.group)
        ]
        assert len(a) == 2 and (a.players == row.players).all()
        np.testing.assert_allclose(a.brier, row.reference, atol=1e-9)
    table.to_csv(DEST / "partnernav.csv", index=False)
    print(table.query("group=='stable' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
