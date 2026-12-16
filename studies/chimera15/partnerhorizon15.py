"""Test nearest-neighbour forecasts on the same stable scenes at 5, 10 and 15 seconds."""

import sys

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from partner15 import targets
from partnertrees15 import fit
from revision15 import windows
from swing15 import DEST, load_forecasts, weights


def main(train, neural):
    from features14 import development

    dev, _, _ = load_forecasts()
    n = len(dev)
    d, h, r, _ = development()
    first, groups = windows(d, h)
    prev = first
    tasks = {}
    for step, prefix in enumerate(("partner", "partnerlong", "partnerfar"), 1):
        if step > 1:
            prev = np.where(prev >= 0, first[prev], -1)
        eligible, now, later = targets(h, prev)
        if train and step > 1:
            fit(d, h, r, prev, eligible, later, n, prefix)
        j = np.flatnonzero(prev[:n] >= 0)
        i = prev[j]
        seconds = dev.seconds.to_numpy()
        assert (seconds[j] - seconds[i] == step * 5).all()
        live = h[:n, -1, :, 5] > 0
        same = np.zeros(n, bool)
        same[i] = (live[j] == live[i]).all(-1)
        tasks[prefix] = (now[:n], later[:n], same)
    common = np.logical_and.reduce([(t >= 0) & same[:, None, None] for _, t, same in tasks.values()])
    rows = []
    for idx, (prefix, (current, future, same)) in enumerate(tasks.items(), 1):
        if neural and idx != 2:
            continue
        pairs = [("distance", "motion"), ("motion", "context"), ("distance", "context")]
        if neural:
            pairs = [(key, "moving") for key in ("static", "swapped", "current", "context")]
        for suffix in ("", "maps"):
            pred = {k: np.load(DEST / f"{prefix}{suffix}-local-{k}.npy") for k in set(sum(pairs, ()))}
            for side, label in enumerate(("team", "opponents")):
                t = future[:, side]
                valid = t >= 0
                error = {}
                hits = {}
                for key, v in pred.items():
                    q = v[:, side]
                    np.testing.assert_allclose(q[valid].sum(-1), 1, atol=1e-6)
                    assert np.all(q[valid][~eligible[:n, side][valid]] == 0)
                    error[key] = ((q - np.eye(10)[t.clip(min=0)]) ** 2).sum(-1)
                    hits[key] = q.argmax(-1) == t
                for group, mask in dict(
                    stable=valid & same[:, None],
                    matched=common[:, side],
                    quiet=common[:, side] & groups["quiet"][:n, None],
                ).items():
                    count = mask.sum(-1)
                    ix = count > 0
                    frame = dev[ix]
                    wt = weights(frame)

                    def avg(x, mask=mask, ix=ix, count=count):
                        return (x * mask).sum(-1)[ix] / count[ix]

                    for ctrl, key in pairs:
                        old, new = avg(error[ctrl]), avg(error[key])
                        rows.append(
                            dict(
                                split=suffix or "teams",
                                seconds=5 * idx,
                                side=label,
                                group=group,
                                control=ctrl,
                                recipe=key,
                                windows=len(frame),
                                players=count.sum(),
                                persistence=wt @ avg(t == current[:, side]),
                                baseline_hit=wt @ avg(hits[ctrl]),
                                hit=wt @ avg(hits[key]),
                                reference=wt @ old,
                                brier=wt @ new,
                                **interval(frame, wt, old - new),
                            )
                        )
    table = pd.DataFrame(rows)
    table.to_csv(DEST / ("partnerlong.csv" if neural else "partnerhorizon.csv"), index=False)
    print(table.query("group=='matched' and split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main("--fit" in sys.argv, "--neural" in sys.argv)
